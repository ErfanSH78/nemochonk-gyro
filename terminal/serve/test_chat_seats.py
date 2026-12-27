"""More chats than batch slots: the chats that are at work keep their slots (serve/chat_seats.py)."""
import threading
import time
import unittest

from serve.chat_seats import ChatSeats
from serve.server import StrataEngine
from serve.test_parallel import FakeEngineCase

TURN = StrataEngine.TURN_ID
SYSTEM = [TURN] + [7] * 3000                  # what every chat of one client starts with


def chat(name: int, turns: int = 1) -> list[int]:
    """The prompt of a chat's turn number `turns`: the history, then the assistant header."""
    p = list(SYSTEM)
    for t in range(turns):
        p += [TURN] + [100 + name, t] * 300
    return p + [TURN, 9]


class Seats(unittest.TestCase):
    def setUp(self):
        self.s = ChatSeats(TURN)
        self.s.reset(2)

    def request(self, prompt, now):
        w = self.s.arrive(prompt, now)
        return w, self.s.sit(w, now)

    def reply(self, prompt, now, end):
        w, ok = self.request(prompt, now)
        self.assertTrue(ok)
        self.s.leave(w, end)

    def test_a_third_chat_waits_while_two_are_at_work_and_they_go_on(self):
        self.reply(chat(1), 0, 5)
        self.reply(chat(2), 0, 5)
        c, ok = self.request(chat(3), 6)
        self.assertFalse(ok)
        for turn in range(2, 12):              # both answer again every 10 s
            t = turn * 10
            self.reply(chat(1, turn), t, t + 5)
            self.reply(chat(2, turn), t, t + 5)
            self.assertFalse(self.s.sit(c, t + 6))

    def test_it_takes_the_place_of_a_chat_quiet_for_30_s(self):
        self.reply(chat(1), 0, 5)
        self.reply(chat(2), 0, 8)
        c, ok = self.request(chat(3), 10)
        self.assertFalse(ok)
        self.assertFalse(self.s.sit(c, 34.9))
        self.assertTrue(self.s.sit(c, 35))
        self.assertTrue(self.request(chat(2, 2), 36)[1])       # chat 2 kept its place,
        self.assertFalse(self.request(chat(1, 2), 36)[1])      # the quiet one lost it

    def test_two_fast_clients_do_not_keep_a_third_chat_out(self):
        self.reply(chat(1), 0, 1)
        self.reply(chat(2), 0, 1.01)
        c, ok = self.request(chat(3), 1.02)
        self.assertFalse(ok)
        t = 121.02                             # 120 s later both have just answered and send their next turn 20 ms after it
        self.s.seats[0].last, self.s.seats[1].last = t, t + 0.01
        a, ok = self.request(chat(1, 2), t + 0.02)
        self.assertFalse(ok)
        self.assertTrue(self.request(chat(2, 2), t + 0.02)[1])
        self.assertFalse(self.s.sit(c, t + 0.05))
        self.assertTrue(self.s.sit(c, t + 0.11))
        self.assertFalse(self.s.sit(a, t + 0.11))

    def test_after_two_minutes_it_goes_next_but_never_over_a_running_request(self):
        a, _ = self.request(chat(1), 0)
        b, _ = self.request(chat(2), 0)
        c, _ = self.request(chat(3), 1)
        self.assertFalse(self.s.sit(c, 500))                   # both still write
        self.s.leave(a, 500)
        self.assertFalse(self.s.sit(c, 500))                   # (that request may go on with another pass)
        self.assertTrue(self.s.sit(c, 500.1))

    def test_two_minutes_are_not_shortened_for_a_busy_chat(self):
        self.reply(chat(1), 0, 100)
        self.reply(chat(2), 0, 100)
        c, _ = self.request(chat(3), 0)
        self.assertFalse(self.s.sit(c, 119))
        self.assertTrue(self.s.sit(c, 120))

    def test_waiting_chats_go_in_the_order_they_came(self):
        self.reply(chat(1), 0, 0)
        self.reply(chat(2), 0, 20)
        c, _ = self.request(chat(3), 1)
        d, _ = self.request(chat(4), 2)
        self.assertFalse(self.s.sit(d, 31))
        self.assertTrue(self.s.sit(c, 31))
        self.assertFalse(self.s.sit(d, 31))
        self.assertTrue(self.s.sit(d, 50))

    def test_one_that_leaves_the_line_lets_the_next_one_go(self):
        self.reply(chat(1), 0, 0)
        self.reply(chat(2), 0, 0)
        c, _ = self.request(chat(3), 1)
        d, _ = self.request(chat(4), 2)
        self.s.leave(c, 3)
        self.assertTrue(self.s.sit(d, 31))

    def test_a_waiting_request_goes_on_when_its_own_chat_gets_a_place(self):
        self.reply(chat(1), 0, 0)
        self.reply(chat(2), 0, 25)
        c, _ = self.request(chat(3), 1)
        again, ok = self.request(chat(3), 2)                    # the client sent it again
        self.assertFalse(ok)
        self.assertTrue(self.s.sit(c, 30))
        self.assertTrue(self.s.sit(again, 30))

    def test_a_chat_whose_last_messages_were_replaced_keeps_its_place(self):
        self.reply(chat(1, 20), 0, 5)
        self.reply(chat(2, 20), 0, 5)
        self.assertFalse(self.request(chat(3), 6)[1])
        self.assertTrue(self.request(chat(1, 15) + [TURN] + [55] * 100 + [TURN, 9], 6)[1])

    def test_a_new_chat_is_not_taken_for_a_young_one_of_the_same_client(self):
        self.reply(chat(1), 0, 5)
        self.reply([TURN] + [8] * 2500 + [TURN] + [50] * 100 + [TURN, 9], 0, 5)      # another client's chat
        self.assertFalse(self.request(chat(3), 6)[1])

    def test_nor_when_both_start_with_the_same_two_messages(self):
        head = SYSTEM + [TURN] + [33] * 500
        self.reply(head + [TURN] + [1] * 300 + [TURN, 9], 0, 5)
        self.reply(chat(2), 0, 5)
        self.assertFalse(self.request(head + [TURN] + [3] * 300 + [TURN, 9], 6)[1])

    def test_a_restart_without_slots_lets_the_waiting_requests_go(self):
        self.reply(chat(1), 0, 5)
        self.reply(chat(2), 0, 5)
        c, _ = self.request(chat(3), 6)
        self.s.reset(0)
        self.assertTrue(self.s.sit(c, 7))
        self.assertEqual(self.s.line, [])
        self.s.leave(c, 8)
        self.assertEqual(self.s.line, [])

    def test_a_later_pass_of_a_request_does_not_wait(self):
        a, _ = self.request(chat(1), 0)
        self.s.leave(a, 5)
        self.reply(chat(2), 0, 100)
        self.assertTrue(self.request(chat(3), 40)[1])           # took chat 1's place
        w = self.s.arrive(chat(1) + [3], 41, a.seat)
        self.assertTrue(self.s.sit(w, 41))
        self.s.leave(w, 42)


class ThroughTheEngine(FakeEngineCase):
    """The real StrataEngine in front of the fake engine of test_parallel."""

    def setUp(self):
        self.start(2)
        self.engine.seats.QUIET_S = 1.0

    def run_one(self, prompt, cancel=None):
        return [t for t in self.engine.generate(prompt, 64, {}, cancel or threading.Event()) if t is not None]

    def test_a_third_chat_waits_and_then_answers(self):
        self.assertTrue(self.run_one(chat(1)))
        self.assertTrue(self.run_one(chat(2)))
        t0, took = time.monotonic(), []
        th = threading.Thread(target=lambda: took.append((self.run_one(chat(3)), time.monotonic() - t0)))
        th.start()
        self.assertTrue(self.run_one(chat(2, 2)))
        th.join(30)
        self.assertTrue(took and took[0][0])
        self.assertGreater(took[0][1], 0.7)
        self.assertEqual((len(self.engine.seats.line), [s.running for s in self.engine.seats.seats]), (0, [0, 0]))

    def test_after_the_longest_wait_it_gets_in_between_the_calls_of_fast_chats(self):
        self.engine.seats.QUIET_S, self.engine.seats.WAIT_S = 60.0, 2.0
        end, took = threading.Event(), []

        def work(name):
            turn = 0
            while not end.is_set():
                turn += 1
                self.run_one(chat(name, turn % 3 + 1))
                time.sleep(0.25)
        ths = [threading.Thread(target=work, args=(n,)) for n in (1, 2)]
        for th in ths:
            th.start()
        time.sleep(1.0)
        t0 = time.monotonic()
        third = threading.Thread(target=lambda: took.append((self.run_one(chat(3)), time.monotonic() - t0)))
        third.start()
        third.join(20)
        end.set()
        for th in ths:
            th.join(90)
        self.assertTrue(took and took[0][0])
        self.assertGreater(took[0][1], 1.9)
        self.assertLess(took[0][1], 8.0)

    def test_a_short_request_does_not_wait(self):
        self.run_one(chat(1)); self.run_one(chat(2))
        t0 = time.monotonic()
        self.assertTrue(self.run_one([5] * 50))
        self.assertLess(time.monotonic() - t0, 0.9)

    def test_a_client_that_leaves_while_waiting_leaves_the_line(self):
        self.engine.seats.QUIET_S = 60.0
        self.run_one(chat(1)); self.run_one(chat(2))
        cancel = threading.Event()
        th = threading.Thread(target=self.run_one, args=(chat(3), cancel))
        th.start()
        time.sleep(0.5)
        self.assertEqual(len(self.engine.seats.line), 1)
        cancel.set()
        th.join(10)
        self.assertFalse(th.is_alive())
        self.assertEqual(self.engine.seats.line, [])


if __name__ == "__main__":
    unittest.main()
