import asyncio

import pytest

from gateway.breaker import CircuitBreaker
from gateway.errors import ApiError
from gateway.routing import LeastBusy
from gateway.scheduler import FairQueue, NoWorkerAvailable, Scheduler, Ticket
from gateway.workers import Worker


def drain(queue, count):
    return [queue.pop().user for _ in range(count)]


class TestFairQueue:
    def test_a_flood_does_not_delay_a_light_user(self):
        queue = FairQueue()
        for _ in range(100):
            queue.push(Ticket("heavy", 100))
        queue.pop()
        queue.push(Ticket("light", 100))
        assert "light" in drain(queue, 2)

    def test_first_come_first_served_when_fairness_is_off(self):
        queue = FairQueue(fair=False)
        for user in ("heavy", "heavy", "heavy", "light"):
            queue.push(Ticket(user, 100))
        assert drain(queue, 4) == ["heavy", "heavy", "heavy", "light"]

    def test_shares_are_by_tokens_not_by_requests(self):
        queue = FairQueue()
        for _ in range(40):
            queue.push(Ticket("big", 300))
            queue.push(Ticket("small", 100))
        order = drain(queue, 40)
        assert order.count("small") == pytest.approx(3 * order.count("big"), abs=2)

    def test_being_away_does_not_earn_credit(self):
        queue = FairQueue()
        for _ in range(50):
            queue.push(Ticket("steady", 100))
        drain(queue, 30)
        for _ in range(20):
            queue.push(Ticket("returning", 100))
        assert 4 <= drain(queue, 10).count("returning") <= 6

    def test_correcting_an_estimate_changes_the_next_turn(self):
        queue = FairQueue()
        first = {user: Ticket(user, 100) for user in ("a", "b")}
        for ticket in (*first.values(), Ticket("a", 100), Ticket("b", 100)):
            queue.push(ticket)
        assert set(drain(queue, 2)) == {"a", "b"}
        queue.correct(first["a"], used=600)
        assert drain(queue, 1) == ["b"]

    def test_a_request_that_never_ran_earns_no_credit(self):
        """Refused requests were never charged. A refund would reward flooding."""
        queue = FairQueue()
        for user in ("heavy", "light", "heavy", "light"):
            queue.push(Ticket(user, 100))
        drain(queue, 2)
        for _ in range(50):
            queue.correct(Ticket("heavy", 100), used=0)
        assert set(drain(queue, 2)) == {"heavy", "light"}
        assert queue.served["heavy"] == queue.served["light"]


@pytest.fixture
def workers():
    pair = [Worker(i, f"http://w{i}", CircuitBreaker(failure_limit=1)) for i in range(2)]
    for worker in pair:
        worker.healthy = True
    return pair


def make(workers, **changes):
    options = dict(max_inflight_per_worker=1, max_queue=10, max_queue_per_user=5, queue_timeout_s=5)
    return Scheduler(workers, LeastBusy(), **(options | changes))


async def waiting(scheduler, ticket):
    task = asyncio.create_task(scheduler.acquire(ticket))
    await asyncio.sleep(0)
    return task


async def test_waits_for_a_free_slot(workers):
    scheduler = make(workers)
    first = await scheduler.acquire(Ticket("a", 1))
    await scheduler.acquire(Ticket("a", 1))
    third = await waiting(scheduler, Ticket("a", 1))
    assert not third.done()
    first.finish(True)
    assert (await third).worker is first.worker


async def test_finishing_twice_frees_one_slot(workers):
    lease = await make(workers).acquire(Ticket("a", 1))
    lease.finish(True)
    lease.finish(True)
    assert lease.worker.inflight == 0


async def test_cancelling_while_waiting_leaves_nothing_behind(workers):
    scheduler = make(workers)
    leases = [await scheduler.acquire(Ticket("a", 1)) for _ in workers]
    task = await waiting(scheduler, Ticket("a", 1))
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert len(scheduler.queue) == 0
    for lease in leases:
        lease.finish(True)
    assert [w.inflight for w in workers] == [0, 0]


async def test_cancelling_at_the_moment_a_slot_is_granted(workers):
    """The slot was given to a request that no longer exists, so it must be returned."""
    scheduler = make(workers)
    leases = [await scheduler.acquire(Ticket("a", 1)) for _ in workers]
    task = await waiting(scheduler, Ticket("a", 1))
    leases[0].finish(True)  # grants the slot, but the task has not run yet
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    leases[1].finish(True)
    assert [w.inflight for w in workers] == [0, 0]


@pytest.mark.parametrize("tried", [set(), {"w1"}])
async def test_slot_freed_just_after_a_waiting_request_was_cancelled(workers, tried):
    """The cancelled request is still in the queue, because its task has not run yet."""
    scheduler = make(workers)
    leases = {}
    for _ in workers:
        lease = await scheduler.acquire(Ticket("a", 1))
        leases[lease.worker.name] = lease
    gone = await waiting(scheduler, Ticket("a", 1, tried=tried))
    next_up = await waiting(scheduler, Ticket("a", 1))
    gone.cancel()
    leases["w0"].finish(True)  # must not raise, and must not go to the cancelled request
    await asyncio.gather(gone, return_exceptions=True)
    async with asyncio.timeout(1):
        (await next_up).finish(True)
    leases["w1"].finish(True)
    assert gone.cancelled()
    assert [w.inflight for w in workers] == [0, 0]
    assert len(scheduler.queue) == 0


async def test_retry_skips_tried_workers_and_goes_first(workers):
    scheduler = make(workers)
    leases = [await scheduler.acquire(Ticket("a", 1)) for _ in workers]
    ordinary = await waiting(scheduler, Ticket("a", 1))
    retry = await waiting(scheduler, Ticket("a", 1, tried={"w0"}))
    by_name = {lease.worker.name: lease for lease in leases}
    by_name["w1"].finish(True)
    assert (await retry).worker.name == "w1"
    assert not ordinary.done()
    by_name["w0"].finish(True)
    assert (await ordinary).worker.name == "w0"


async def test_no_worker_available(workers):
    scheduler = make(workers)
    with pytest.raises(NoWorkerAvailable):
        await scheduler.acquire(Ticket("a", 1, tried={"w0", "w1"}))
    workers[0].healthy = False
    (await scheduler.acquire(Ticket("a", 1))).finish(False)  # opens w1's circuit
    with pytest.raises(NoWorkerAvailable):
        await scheduler.acquire(Ticket("a", 1))


async def test_queue_limits_and_retry_after(workers):
    scheduler = make(workers, max_queue=3, max_queue_per_user=2)
    for _ in workers:
        await scheduler.acquire(Ticket("a", 1))
    tasks = [await waiting(scheduler, Ticket("a", 1)) for _ in range(2)]
    with pytest.raises(ApiError) as own_limit:
        await scheduler.acquire(Ticket("a", 1))
    assert own_limit.value.status == 429
    tasks.append(await waiting(scheduler, Ticket("b", 1)))
    with pytest.raises(ApiError) as full:
        await scheduler.acquire(Ticket("c", 1))
    assert full.value.status == 503
    assert int(full.value.headers["Retry-After"]) >= 1
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def test_waiting_too_long_gives_503(workers):
    scheduler = make(workers, queue_timeout_s=0.02)
    for _ in workers:
        await scheduler.acquire(Ticket("a", 1))
    with pytest.raises(ApiError) as error:
        await scheduler.acquire(Ticket("a", 1))
    assert error.value.code == "queue_timeout"
    assert len(scheduler.queue) == 0


async def test_expected_output_follows_what_answers_really_use(workers):
    scheduler = make(workers)
    for _ in range(100):
        scheduler.note_output(Ticket("a", 1, max_output=1000), tokens=100)
    ticket = Ticket("a", 1, max_output=500)
    await scheduler.acquire(ticket)
    assert ticket.expected_output == pytest.approx(50, rel=0.01)
