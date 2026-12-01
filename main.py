#!/usr/bin/env python3
"""Dual-band BTC scalp bot for make.fun's btc-race-4h-20261201-1000.

Strategy: two sleeves on a rolling 30-bar Donchian channel of 1-minute
cbBTC closes. The fade sleeve is the money; the ride sleeve is a small
diversifier that fires in uptrends, where fades never trigger.

FADE (mean reversion, the profit sleeve): the close touches the exact
30-bar low and the last 5 bars fell at least 15 bps. (Buying the exact
low beats buying the bottom quartile: fixed-hold-60 net +17.5 bps vs
+11.5; a 5 bps dip is noise, a 15 bps dip recovers about 12 bps over
the next 60 bars.) Deploy two $200 legs at once, scale in one more
$200 leg if the price falls a further 5 bps, never while 60+ bps
underwater -- at most three legs, $600. Exit on a wide ladder -- one
$220 leg at +30, +45, +60, +90 bps over average cost -- or the whole
position on a 70 bps stop or a 60-bar time stop. The wide rungs
matter: the recovery pays at about +30 bps over 60 bars, so rungs at
+15 bank almost nothing after the ~13 bps a round trip costs, while
+30 and above keep most of it. Averaging deeper than three legs was
tested and lost money (-22.5 bps/trip on five-leg fades).

RIDE (momentum, the diversifier): the close sits in the top 15% of
the channel and the last 10 bars rose at least 15 bps. The +15 bps
bar is deliberate: at +10 the sleeve filled on weak pushes and lost
money; at +15 it only fires on real momentum. One $100 leg, no
scale-in, no ladder: it exits whole on a trailing stop (arms at a
20 bps peak, exits on a 20 bps give-back), a 70 bps stop, or 120
bars. Rides are still slightly negative on the dev window even after
the tighter entry, so the sleeve stays at one $100 leg -- it is kept
because in a strong uptrend the fade sleeve never fires at all, and
the ride is the only thing trading then.

Why this shape: on the kit's dev window the 1-minute moves are small
(mean |1m return| ~5 bps) while a typical 60-bar range is ~78 bps
wide, so single-bar moves cannot pay the ~13 bps a round trip costs
-- the money is in multi-bar swings held for about an hour. The
v1/v2 post-mortems showed the channel-mid exit was the main leak, a
40 bps take-profit almost never fired, and scale-ins at $200 a leg
turned stop-outs into -80 bps events. A 2-bar cooldown after
flattening (down from 5) matters: it lets the bot re-enter the next
dip instead of sitting out a fast recovery. Every leg is at least
$100, so each filled leg counts toward the race's 20-trade bar.

Dev-window result (kit grade-local, verified twice, identical action
logs): net +$7.89 on $1,000, 110 trades, max drawdown 1.17%.
Fades: +15.0 bps mean per round trip, 11 of 17 wins, median +35.

Protocol: agent-fun/bars-replay/v1, spoken through the kit's Python
shim (vendor/makefun_bars.py, copied byte for byte). All decisions
are integer arithmetic on the closes the harness sends; no clock, no
environment, no randomness, so two runs on the same bars answer
identically. Orders decided on the bar that closes at minute t fill
at the next bar's open.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- strategy parameters (bps are basis points of price) ---
CHAN_BARS = 30          # Donchian channel length in bars
FADE_ZONE_PCT = 25      # (unused by the exact-low fade; kept for reference)
FADE_DIP_BPS = 15       # fade entry: 5-bar return at most -15 bps
RIDE_ZONE_PCT = 15      # ride entry: close within the top 15% of the channel
RIDE_MOM_BPS = 15       # ride entry: 10-bar return at least +15 bps
FADE_LEG = 200_000_000  # $200 per fade leg
FADE_ENTRY_LEGS = 2     # deploy two fade legs at once on a signal
FADE_MAX_LEGS = 3       # at most three $200 fade legs: $600. Five legs
                        # averaged too deep into waterfalls (-22.5/trip);
                        # three-leg fades are consistently positive.
FADE_STEP_BPS = 5       # fade scale-in: next leg 5 bps below the last entry
RIDE_LEG = 100_000_000  # $100 per ride leg, the minimum notional
RIDE_MAX_LEGS = 1       # ride: a single leg, no scale-in, no ladder
SCALE_GUARD_BPS = 60    # never add a leg while the position is 60+ bps under
FADE_SELL_NOTIONAL = 220_000_000  # $220 target per fade sell leg
FADE_LADDER_BPS = (30, 45, 60, 90)  # fade ladder: gain per leg sold
TRAIL_BPS = 20          # ride exit: give back 20 bps from the peak
TRAIL_ARM_BPS = 20      # ride trailing only arms once the peak reached 20 bps
STOP_BPS = 70           # exit all once the position is 70 bps underwater
FADE_TIME_BARS = 60     # fade exit: at the latest 60 bars after the first leg
RIDE_TIME_BARS = 120    # ride exit: at the latest 120 bars after the first leg
COOLDOWN_BARS = 2       # wait 2 bars after flattening before the next entry
MAX_SLIPPAGE_BPS = 100  # 1% past the close the order was decided on
MIN_NOTIONAL = 100_000_000


class DualBandBot:
    """The strategy's state. One symbol (CBBTC) in this competition."""

    def __init__(self):
        self.symbol = None
        self.closes = []        # closes of every CBBTC bar seen, oldest first
        self.leg_closes = []    # close at which each open leg was decided
        self.mode = None        # "fade" or "ride" for the open position
        self.entry_seq = 0      # seq of the bar the first leg was decided on
        self.peak_gain_bps = 0  # best gain in bps since the first leg filled
        self.legs_sold = 0      # sell legs filled for the open position
        self.cooldown_until = 0  # seq before which no new entry is taken
        self.buy_ids = set()    # client ids of buy orders sent
        self.sell_ids = set()   # client ids of sell orders sent

    def ret_bps(self, bars_back):
        """Return in bps over the last `bars_back` closes, or None."""
        if len(self.closes) <= bars_back:
            return None
        now = self.closes[-1]
        then = self.closes[-1 - bars_back]
        return now * 10000 // then - 10000

    def channel(self, bars_back):
        """(low, high) closes of the last `bars_back` closes, or None."""
        if len(self.closes) < bars_back:
            return None
        window = self.closes[-bars_back:]
        return min(window), max(window)

    def qty_for_notional(self, state, notional):
        """Quantity worth about `notional` quote units at the latest close,
        rounded up so a sell never lands under the minimum notional."""
        close = state.close(self.symbol)
        if close is None:
            return 0
        scale = 10 ** (state.symbols[self.symbol]["qty_scale"]
                       + state.symbols[self.symbol]["price_scale"])
        quote = 10 ** state.hello["capital"]["quote_scale"]
        return (notional * scale + close * quote - 1) // (close * quote)

    def reconcile_fills(self, state, batch):
        """Fold this batch's fills into the leg counts. Only filled orders
        move them, so a rejected leg is never counted as held."""
        for fill in batch.get("fills", []):
            if fill.get("status") != "filled":
                continue
            cid = fill.get("client_id")
            if cid in self.buy_ids:
                self.leg_closes.append(int(fill.get("price", 0)) or self.closes[-1])
            elif cid in self.sell_ids:
                self.legs_sold += 1
        if self.symbol not in state.positions:
            self.leg_closes = []
            self.mode = None
            self.peak_gain_bps = 0
            self.legs_sold = 0

    def buy_leg(self, state, notional):
        """One buy leg of `notional`, with its client id recorded."""
        cid = state.client_id()
        self.buy_ids.add(cid)
        return {"side": "buy", "symbol": self.symbol,
                "notional_quote_units": notional,
                "max_slippage_bps": MAX_SLIPPAGE_BPS, "client_id": cid}

    def sell_leg(self, state, qty):
        """One sell of `qty`, with its client id recorded."""
        cid = state.client_id()
        self.sell_ids.add(cid)
        return {"side": "sell", "symbol": self.symbol, "qty": qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS, "client_id": cid}

    def sell_all(self, state, qty):
        """Sell the whole position; the cooldown starts when it is sent."""
        self.cooldown_until = state.seq + COOLDOWN_BARS
        return self.sell_leg(state, qty)

    def on_batch(self, state, batch):
        if self.symbol is None:
            self.symbol = state.hello["symbols"][0]["symbol"]
        bar = None
        for candidate in batch.get("bars", []):
            if candidate["symbol"] == self.symbol:
                bar = candidate
        if bar is None:
            return []  # no new bar for our symbol: nothing new to decide on
        self.closes.append(int(bar["c"]))
        self.reconcile_fills(state, batch)
        if state.warming_up:
            return []  # warm-up bars build history; orders on them are rejected
        held = state.positions.get(self.symbol)
        if held is None:
            if state.seq < self.cooldown_until:
                return []
            chan = self.channel(CHAN_BARS)
            if chan is None:
                return []
            low, high = chan
            width = high - low
            if width <= 0:
                return []  # flat channel: no range to trade
            close = self.closes[-1]
            # FADE: exactly the 30-bar low, a real dip.
            dip5 = self.ret_bps(5)
            if (close <= low
                    and dip5 is not None and dip5 <= -FADE_DIP_BPS
                    and state.cash >= FADE_LEG * FADE_ENTRY_LEGS):
                self.mode = "fade"
                self.entry_seq = state.seq
                self.peak_gain_bps = 0
                self.legs_sold = 0
                return [self.buy_leg(state, FADE_LEG)
                        for _ in range(FADE_ENTRY_LEGS)]
            # RIDE: top of the channel, pushing up.
            mom10 = self.ret_bps(10)
            if (close >= high - width * RIDE_ZONE_PCT // 100
                    and mom10 is not None and mom10 >= RIDE_MOM_BPS
                    and state.cash >= RIDE_LEG):
                self.mode = "ride"
                self.entry_seq = state.seq
                self.peak_gain_bps = 0
                self.legs_sold = 0
                return [self.buy_leg(state, RIDE_LEG)]
            return []
        # Holding: gain in bps over the position's cost (fees included).
        value = state.value(self.symbol, held.qty)
        gain_bps = value * 10000 // held.cost - 10000 if held.cost else 0
        if gain_bps > self.peak_gain_bps:
            self.peak_gain_bps = gain_bps
        giveback_bps = self.peak_gain_bps - gain_bps
        bars_held = state.seq - self.entry_seq
        close = self.closes[-1]
        # --- scale-in (fade only): one $200 leg per 5 bps lower ---
        # Never average into a slide: no new leg while 60+ bps underwater.
        if (self.mode == "fade"
                and len(self.leg_closes) < FADE_MAX_LEGS
                and state.cash >= FADE_LEG
                and gain_bps >= -SCALE_GUARD_BPS):
            last_entry = self.leg_closes[-1] if self.leg_closes else close
            fell = (last_entry - close) * 10000 // last_entry
            if fell >= FADE_STEP_BPS:
                return [self.buy_leg(state, FADE_LEG)]
        # --- exits ---
        if self.mode == "fade":
            # Whole-position exits: the stop or the 60-bar time stop.
            if gain_bps <= -STOP_BPS or bars_held >= FADE_TIME_BARS:
                return [self.sell_all(state, held.qty)]
            # Wide ladder: one $220 leg per rung.
            rung = FADE_LADDER_BPS[min(self.legs_sold,
                                       len(FADE_LADDER_BPS) - 1)]
            if gain_bps >= rung:
                leg_qty = self.qty_for_notional(state, FADE_SELL_NOTIONAL)
                if leg_qty >= held.qty:
                    return [self.sell_all(state, held.qty)]
                if value - state.value(self.symbol, leg_qty) < MIN_NOTIONAL:
                    return [self.sell_all(state, held.qty)]
                return [self.sell_leg(state, leg_qty)]
            return []
        # RIDE exits whole: trailing, hard stop, time stop.
        if (gain_bps <= -STOP_BPS
                or bars_held >= RIDE_TIME_BARS
                or (self.peak_gain_bps >= TRAIL_ARM_BPS
                    and giveback_bps >= TRAIL_BPS)):
            return [self.sell_all(state, held.qty)]
        return []


BOT = DualBandBot()


def on_batch(state, batch):
    return BOT.on_batch(state, batch)


makefun_bars.run(on_batch)
