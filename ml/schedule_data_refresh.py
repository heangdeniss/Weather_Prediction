"""
Scheduled data refresh and model retraining every 15 minutes.

Usage:
    python schedule_data_refresh.py

This script:
- Runs prepare_training_data.py, live_retrain.py, and train_model.py immediately on startup
- Then runs all three every 15 minutes
- Step 1: Full refresh of all data with deduplication (prepare_training_data.py)
- Step 2: Incremental fetch of new data (live_retrain.py)
- Step 3: Model retraining to ensure updated training timestamp (train_model.py)
- Logs all operations with timestamps
"""

import logging
import os
import sys
from datetime import datetime

from apscheduler.schedulers.blocking import BlockingScheduler

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), "scheduler.log")),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def full_refresh_cycle():
    """Execute full data refresh with deduplication."""
    logger.info("Step 1: Running full data refresh (prepare_training_data.py)...")
    try:
        import prepare_training_data

        prepare_training_data.main()
        logger.info("✓ Full data refresh completed successfully")
        return True
    except Exception as exc:
        logger.error(f"✗ Full data refresh failed: {exc}", exc_info=True)
        return False


def incremental_retrain_cycle():
    """Execute incremental data fetch and model retraining."""
    logger.info("Step 2: Running incremental retrain (live_retrain.py)...")
    try:
        import live_retrain

        live_retrain.main()
        logger.info("✓ Incremental retrain completed successfully")
        return True
    except Exception as exc:
        # Don't fail if live_retrain returns early (no new data)
        if "No new labeled rows" in str(exc) or "No new labeled rows" in str(exc.__context__):
            logger.info("ℹ No new data to process, skipping incremental retrain")
            return True
        logger.error(f"✗ Incremental retrain failed: {exc}", exc_info=True)
        return False


def ensure_model_retrain():
    """Ensure model is always retrained after data refresh."""
    logger.info("Step 3: Ensuring model is retrained...")
    try:
        import train_model

        train_model.main()
        logger.info("✓ Model retrain completed successfully")
        return True
    except Exception as exc:
        logger.error(f"✗ Model retrain failed: {exc}", exc_info=True)
        return False


def combined_retrain():
    """Execute full data refresh and model retrain."""
    logger.info("=" * 80)
    logger.info(f"Starting scheduled retrain cycle at {datetime.now()}")
    logger.info("=" * 80)

    success1 = full_refresh_cycle()
    success2 = ensure_model_retrain()

    logger.info("=" * 80)
    if success1 and success2:
        logger.info(f"✓ Full cycle completed successfully at {datetime.now()}")
    else:
        logger.warning(f"⚠ Cycle completed with errors at {datetime.now()}")
    logger.info("=" * 80)


def main():
    """Start the scheduler."""
    logger.info("=" * 80)
    logger.info(f"Scheduler started at {datetime.now()}")
    logger.info("=" * 80)

    # Run immediately on startup
    logger.info("Running initial combined cycle...")
    combined_retrain()

    # Then schedule recurring job every 15 minutes
    scheduler = BlockingScheduler()

    scheduler.add_job(
        combined_retrain,
        "interval",
        minutes=15,
        id="combined_retrain_job",
        name="Combined Retrain Job (Full Refresh + Incremental)",
        misfire_grace_time=60,
    )

    logger.info("=" * 80)
    logger.info("Recurring job scheduled: combined_retrain every 15 minutes")
    logger.info("=" * 80)

    try:
        scheduler.start()
    except KeyboardInterrupt:
        logger.info("Scheduler stopped by user")
        scheduler.shutdown()


if __name__ == "__main__":
    main()
