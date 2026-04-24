
import logging
import argparse
import sys
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logging.getLogger('elastic_transport').setLevel(logging.WARNING)
logging.getLogger('elasticsearch').setLevel(logging.WARNING)
logging.getLogger('urllib3').setLevel(logging.WARNING)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.engine import Engine
from config.config import Config

from experiment.loggers import ContentLogger, BeliefLogger, ExperimentLogger

logger = logging.getLogger("Main")

def main():

    sim_config = Config.get_simulation_config()

    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--steps', type=int, default=sim_config['steps'], help='')
    parser.add_argument('--rounds', type=int, default=sim_config['rounds'], help='')
    parser.add_argument('--init-db', action='store_true', help='')

    parser.add_argument('--user-ids', type=str, default='', help='')
    args = parser.parse_args()

    ADD_INTELLECTUALS = sim_config['add_intellectuals']
    ADD_ROUND = sim_config['add_round']
    NUM_INTELLECTUALS = sim_config['num_intellectuals']

    logger.info("")

    if args.init_db:
        logger.info("")
        logger.info("")
        return

    engine = Engine()

    simulator = engine.setup_simulator()

    belief_logger = BeliefLogger(engine)

    content_logger = ContentLogger(engine)

    experiment_logger = ExperimentLogger(engine)

    user_ids = None
    if args.user_ids:
        user_ids = [uid.strip() for uid in args.user_ids.split(',')]

    logger.info(f"")

    for round_num in range(args.rounds):
        logger.info(f"")

        if round_num == 0:
            content_logger.set_run_dir(belief_logger.run_dir)
            experiment_logger.set_run_dir(belief_logger.run_dir)

        belief_logger.log_round_state(round_num + 1, "before", user_ids)
        content_logger.log_posts_state(round_num + 1, "before")
        content_logger.log_comments_state(round_num + 1, "before")

        experiment_logger.log_experiment_metrics(
            round_num + 1, "before",
            tracked_user_ids=user_ids
        )

        simulator.set_round_info(round_num + 1, args.rounds)

        simulator.run_simulation(steps=args.steps)

        belief_logger.log_round_state(round_num + 1, "after", user_ids)
        content_logger.log_posts_state(round_num + 1, "after")
        content_logger.log_comments_state(round_num + 1, "after")

        experiment_logger.log_experiment_metrics(
            round_num + 1, "after",
            tracked_user_ids=user_ids
        )

        belief_logger.generate_summary(round_num + 1)
        belief_logger.generate_user_summary(round_num + 1)
        content_logger.generate_post_summary(round_num + 1)
        content_logger.generate_comments_summary(round_num + 1)

        if ADD_INTELLECTUALS and round_num + 1 >= ADD_ROUND:

            intellectual_round = round_num + 1 - ADD_ROUND + 1

            if intellectual_round <= NUM_INTELLECTUALS:
                logger.info(f"")
                try:

                    new_user_ids = engine.user_management.add_intellectual_users(1)
                    logger.info(f"")

                    if user_ids is not None:
                        user_ids.extend(new_user_ids)
                        logger.info("")

                except Exception as e:
                    logger.error(f"")
            else:
                logger.debug(f"")

        if round_num < args.rounds - 1:
            logger.info(f"")

    belief_logger.generate_final_report(args.rounds)
    belief_logger.generate_final_user_report(args.rounds)
    content_logger.generate_final_post_report(args.rounds)
    content_logger.generate_final_comments_report(args.rounds)
    experiment_logger.generate_experiment_summary(args.rounds)

    logger.info("")
    logger.info(f"")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")
    logger.info("")

if __name__ == "__main__":
    main()
