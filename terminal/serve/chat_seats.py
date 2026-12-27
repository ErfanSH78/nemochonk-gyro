"""More chats than batch slots: the chats that are at work keep their slots, the others wait for a place.

Without this every request of a chat without a slot pushes another chat out of its slot, which comes back a moment later and pushes the next
one out: each time the engine saves one conversation and loads another.  Here a chat has a place from its first request on; there are as many
places as slots.  A chat without one waits until a place is free: one whose chat has been quiet for QUIET_S or, once it has waited WAIT_S, the
first one with no request running.  Only who goes next is decided here; the slot itself is still pick_slot's choice.

The caller holds one lock around every call, and calls sit() again when something changed or time passed."""


def agreement(a: list[int], b: list[int]) -> int:
    """How many tokens two prompts share from the start."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class Seat:
    def __init__(self):
        self.prompt: list[int] = []     # the chat's last prompt
        self.turn = 0                   # ... where its last message begins: the next prompt has the same tokens up to there
        self.running = 0
        self.last = 0.0                 # when its last request came or ended


class Request:
    def __init__(self, prompt, now, seat):
        self.prompt, self.arrived, self.seat = prompt, now, seat
        self.checked = -1               # the version of the places `seat` was looked up in
        self.seated = seat is not None


class ChatSeats:
    QUIET_S = 30.0
    WAIT_S = 120.0
    PASS_GAP_S = 0.1                    # a request can be several passes in a row: its place is not taken in the moment between two

    def __init__(self, turn_id: int):
        self.turn_id = turn_id
        self.version = 0
        self.line: list[Request] = []   # requests waiting for a place, in the order they came
        self.reset(0)

    def reset(self, places: int) -> None:
        """A new engine: it holds no chat in a slot."""
        self.places = places
        self.seats: list[Seat] = []
        self.version += 1

    def arrive(self, prompt: list[int], now: float, seat: Seat | None = None) -> Request:
        """`seat`: a later pass of a request that had this place: it goes on at once."""
        r = Request(prompt, now, seat)
        if seat is None:
            self.line.append(r)
        else:
            seat.running += 1
        return r

    def sit(self, r: Request, now: float) -> bool:
        """True: the request may go to the engine now."""
        if r.seated:
            return True
        if r.checked != self.version:
            r.seat, r.checked = self._own_seat(r.prompt), self.version
        if r.seat is not None and self.places > 1:
            # a client that answers within PASS_GAP_S must not take its place back again and again from a chat that waited WAIT_S
            head = next((x for x in self.line if x.seat is None), None)
            idle = [s for s in self.seats if not s.running]
            if head is not None and now - head.arrived >= self.WAIT_S and idle and r.seat is min(idle, key=lambda s: s.last):
                return False
        # (an engine that came back with one slot or none has nothing to share out)
        seat = r.seat or (self._place_for(r, now) if self.places > 1 else Seat())
        if seat is None:
            return False
        seat.prompt = r.prompt
        seat.turn = len(r.prompt) - 1 - r.prompt[::-1].index(self.turn_id) if self.turn_id in r.prompt else len(r.prompt)
        seat.running += 1
        seat.last = now
        self.version += 1
        self.line.remove(r)
        r.seat, r.seated = seat, True
        return True

    def leave(self, r: Request, now: float) -> None:
        """The request is over, or its client left while it waited."""
        if r.seated:
            r.seat.running -= 1
            r.seat.last = now
        else:
            self.line.remove(r)

    def _place_for(self, r: Request, now: float) -> Seat | None:
        """A place for a chat that has none; the longest waiting one goes first."""
        if r is not next(x for x in self.line if x.seat is None):
            return None
        seat = Seat()
        if len(self.seats) < self.places:
            self.seats.append(seat)
            return seat
        idle = [s for s in self.seats if not s.running]
        if not idle:
            return None
        old = min(idle, key=lambda s: s.last)       # (the slot used longest ago, as pick_slot's choice)
        if now - old.last < (self.QUIET_S if now - r.arrived < self.WAIT_S else self.PASS_GAP_S):
            return None
        self.seats[self.seats.index(old)] = seat
        return seat

    def _own_seat(self, prompt: list[int]) -> Seat | None:
        """The place of the chat this prompt goes on with."""
        same = [s for s in self.seats if s.turn > 0 and prompt[:s.turn] == s.prompt[:s.turn]]
        if same:
            return max(same, key=lambda s: s.turn)
        # its last messages were written again (an edit, reasoning left out of the history): most of the chat is still
        # there.  All chats of one client share the system prompt, so it has to be more than that and the first two messages.
        starts = [i for i, t in enumerate(prompt) if t == self.turn_id][:4]
        if len(starts) < 4 or not self.seats:
            return None
        shared, best = max(((agreement(prompt, s.prompt), s) for s in self.seats), key=lambda x: x[0])
        return best if shared >= starts[3] else None
