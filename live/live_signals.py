"""
live/live_signals.py  –  Shadow-mode signal loop (VPS entry point)
==================================================================
Run with:   python -m live.live_signals          (from project root)
Keep alive: systemd (see shadow_summary.md)

Flow per tick:
  1. Fetch fresh daily + 60M NIFTY data from Kite.
  2. Run Gate0→Gate1→Gate2 pipeline via get_full_signals().
  3. Look at the last closed 60M bar.
  4. If it's a new bar (timestamp changed), pass to ShadowTracker.
  5. ShadowTracker:
       • If no virtual trade open and signal fires → ENTRY alert
       • If virtual trade open → update trailing SL, check exits
  6. Sleep 5 minutes and repeat.

No order placement code exists anywhere in this import chain.
"""

from __future__ import annotations
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level    = logging.INFO,
    format   = "%(asctime)s | %(levelname)-8s | %(message)s",
    handlers = [
        logging.FileHandler("live_signals.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# This file lives at <project_root>/live/live_signals.py.
# .parent      = <project_root>/live/
# .parent.parent = <project_root>/           ← what we need on sys.path
# so that "from live.xxx" and "from strategy.xxx" both resolve correctly.
sys.path.insert(0, str(Path(__file__).parent.parent))

from live.live_signal_adapter import get_full_signals
from live.shadow_tracker       import ShadowTracker
from live.alerts               import send_alert

CHECK_INTERVAL_SEC = 300   # poll every 5 minutes

# NSE session: 09:15 – 15:30 IST
MARKET_OPEN  = (9,  15)
MARKET_CLOSE = (15, 30)


def _in_market_hours() -> bool:
    now = datetime.now()
    start = now.replace(hour=MARKET_OPEN[0],  minute=MARKET_OPEN[1],  second=0)
    end   = now.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0)
    return start <= now <= end


def main() -> None:
    tracker = ShadowTracker()
    last_ts = None

    send_alert("🚀 Shadow signal system started.")
    log.info("Shadow signal loop started.")

    while True:
        try:
            if not _in_market_hours():
                time.sleep(CHECK_INTERVAL_SEC)
                continue

            signals_df, df_60m = get_full_signals()
            last_row  = signals_df.iloc[-1]
            latest_ts = last_row["date"]

            # Skip if candle hasn't changed since last check
            if latest_ts == last_ts:
                time.sleep(CHECK_INTERVAL_SEC)
                continue

            last_ts   = latest_ts
            gate0     = last_row["gate0_state"]

            log.info(
                f"Bar {latest_ts} | G0:{gate0:<22} | "
                f"G1:{last_row['gate1_bias']:<16} | "
                f"Sig:{last_row['signal']}"
            )

            tracker.process_bar(
                row         = last_row,
                df_60m      = df_60m,
                gate0_state = gate0,
            )

        except KeyboardInterrupt:
            send_alert("🛑 Shadow system stopped (manual).")
            break
        except Exception as exc:
            log.exception(f"Loop error: {exc}")
            time.sleep(CHECK_INTERVAL_SEC * 2)   # back-off on errors

        time.sleep(CHECK_INTERVAL_SEC)


if __name__ == "__main__":
    main()
