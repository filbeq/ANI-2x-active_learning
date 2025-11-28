import os
import datetime

LOG_FILENAME = 'execution.log'


def _get_timestamp():
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def log_script_start(script_name, round_folder='.'):
    """
    Log the start of a script execution.
    Creates a new log file if it doesn't exist.
    """
    log_path = os.path.join(round_folder, LOG_FILENAME)
    
    with open(log_path, 'a') as log_file:
        log_file.write(f'[{_get_timestamp()}] STARTED: {script_name}\n')
    
    print(f"[LOGGER] Script '{script_name}' started. Logging to {log_path}")


def log_script_end(script_name, round_folder="."):
    """
    Log the successful completion of a script execution.
    """
    log_path = os.path.join(round_folder, LOG_FILENAME)

    with open(log_path, "a") as f:
        f.write(f"[{_get_timestamp()}] COMPLETED: {script_name}\n")

    print(f"[LOGGER] Script '{script_name}' completed successfully.")