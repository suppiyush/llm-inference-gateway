import pytest

from gateway.breaker import CLOSED, HALF_OPEN, OPEN, CircuitBreaker


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def breaker(clock):
    return CircuitBreaker(failure_limit=3, open_seconds=10, clock=clock)


def request(breaker, success):
    breaker.finish_request(breaker.start_request(), success)


def open_it(breaker):
    for _ in range(3):
        request(breaker, False)
    assert breaker.state == OPEN


def test_opens_after_failures_in_a_row(breaker):
    request(breaker, False)
    request(breaker, False)
    assert breaker.state == CLOSED
    request(breaker, False)
    assert breaker.state == OPEN
    assert not breaker.allows_request()


def test_a_success_resets_the_count(breaker):
    for success in (False, False, True, False, False):
        request(breaker, success)
    assert breaker.state == CLOSED


def test_cancelled_requests_do_not_count(breaker):
    for success in (False, False, None, None, None):
        request(breaker, success)
    assert breaker.state == CLOSED


def test_half_open_allows_exactly_one_trial(breaker, clock):
    open_it(breaker)
    clock.now = 10
    assert breaker.state == HALF_OPEN
    assert breaker.allows_request()
    assert breaker.start_request() is True
    assert not breaker.allows_request()


def test_successful_trial_closes(breaker, clock):
    open_it(breaker)
    clock.now = 10
    request(breaker, True)
    assert breaker.state == CLOSED
    request(breaker, False)
    assert breaker.state == CLOSED  # the old failures were forgotten


def test_failed_trial_waits_again(breaker, clock):
    open_it(breaker)
    clock.now = 10
    request(breaker, False)
    assert breaker.state == OPEN
    clock.now = 19.9
    assert breaker.state == OPEN
    clock.now = 20
    assert breaker.state == HALF_OPEN


def test_cancelled_trial_lets_another_trial_start(breaker, clock):
    open_it(breaker)
    clock.now = 10
    request(breaker, None)
    assert breaker.state == HALF_OPEN
    assert breaker.allows_request()


def test_late_result_from_before_opening_is_ignored(breaker, clock):
    early = breaker.start_request()
    open_it(breaker)
    breaker.finish_request(early, True)
    assert breaker.state == OPEN
    clock.now = 10
    trial = breaker.start_request()
    breaker.finish_request(early, False)
    assert not breaker.allows_request()  # the real trial is still running
    breaker.finish_request(trial, True)
    assert breaker.state == CLOSED
