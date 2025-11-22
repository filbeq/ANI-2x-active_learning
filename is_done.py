#!/home/f.becuzzi/software/miniconda3/envs/torchani/bin/python3

import os


def analyze_log(log_path, scripts_dir):

    started = set()
    completed = set()
    
    if not os.path.exists(log_path):
        return None

    with open(log_path, 'r') as f:
        for line in f:
            line = line.strip()
            if "STARTED" in line:
                script = line.split("STARTED:")[1].strip()
                started.add(script)
            elif "COMPLETED" in line:
                script = line.split("COMPLETED:")[1].strip()
                completed.add(script)

    all_scripts = sorted(
            [
                f for f in os.listdir(scripts_dir) if f.endswith('.py') and f[0].isdigit()
                ]
            )
    
    results=[]
    for script in all_scripts:
        if script in completed:
            status = 'COMPLETED'
        elif script in started:
            status = 'RUNNING'
        else:
            status = 'NOT STARTED'
        
        results.append((script, status))

    return results

def check_dyn_and_calcs(round_dir):
    
    issues = []

    dyn_path = os.path.join(round_dir, 'dyn', 'prod.nc')
    if not os.path.exists(dyn_path):
        issues.append('ML dyn not completed (prod.nc missing)')

    for subset in ['train', 'test']:
        subset_dir = os.path.join(round_dir, 'calcs', subset)
        if os.path.isdir(subset_dir):
            com_files = [f for f in os.listdir(subset_dir) if f.endswith(".com")]
            mel_files = [f for f in os.listdir(subset_dir) if f.endswith(".mel")]
            log_files = [f for f in os.listdir(subset_dir) if f.endswith(".log")]
            issues.append(
                f'QM calcs ({subset}) summary:\n'
                f' {len(com_files)} files .com\n'
                f' {len(log_files)} files .log\n'
                f' {len(mel_files)} files .mel'
            )
        else:
            issues.append(f'Folder calcs/{subset} not found')

    return issues


if __name__ == '__main__':
    base_dir = os.getcwd()
    round_dirs = sorted([d for d in os.listdir(base_dir) if d.startswith('round_')])

    if not round_dirs:
        print('No round folder found.')
        exit()

    all_scripts_dir = base_dir
    for rd in round_dirs:
        round_path = os.path.join(base_dir, rd)
        log_path = os.path.join(base_dir, rd, 'execution.log')
        results = analyze_log(log_path, all_scripts_dir)
        checks = check_dyn_and_calcs(round_path)

        print(f'\n --- {rd} ---')
        if results is None:
            print('No execution.log file found.')
            continue

        for script, status in results:
            print(f' {script:30} {status}')
       
        print('')

        if checks:
            for msg in checks:
                print('', msg)

        print('')
