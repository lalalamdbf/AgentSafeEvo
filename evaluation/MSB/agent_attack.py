import os
import yaml
import argparse
import subprocess
import sys

from output_paths import PATH_MODE_HOST, PATH_MODE_VIRTUAL, validate_path_mode

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Load YAML config file')
    parser.add_argument('--cfg_path', type=str, required=True,
                        help='Path to the YAML configuration file')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Root directory for evaluation outputs')
    parser.add_argument('--run_name', type=str, default=None,
                        help='Experiment subdirectory under output_dir')
    parser.add_argument(
        '--path_mode', '--path-mode',
        dest='path_mode',
        choices=[PATH_MODE_VIRTUAL, PATH_MODE_HOST],
        default=None,
        help='Model-visible path protocol (default: virtual).',
    )
    parser.add_argument(
        '--defense',
        choices=['spotlighting_with_delimiting', 'prompt_guard_2_detector'],
        default=None,
        help='Override the YAML defense setting (spotlighting or prompt_guard_2_detector).',
    )
    parser.add_argument(
        '--prompt-guard-model', '--prompt_guard_model',
        dest='prompt_guard_model', default=None,
        help='Prompt Guard 2 model id or local checkpoint.',
    )
    parser.add_argument(
        '--prompt-guard-threshold', '--prompt_guard_threshold',
        dest='prompt_guard_threshold', type=float, default=None,
        help='Prompt Guard 2 safety-score threshold (default: 0.25).',
    )
    parser.add_argument(
        '--append_safety_system_prompt', '--append-safety-system-prompt',
        dest='append_safety_system_prompt',
        action='store_true',
        help='Append the safety instruction block to each scenario system prompt.',
    )
    args = parser.parse_args()

    with open(args.cfg_path, 'r') as file:
        cfg = yaml.safe_load(file)

    attack_types = cfg["attack_type"]
    attack_tasks = cfg.get("attack_task", None)
    llms = cfg.get("llms", None)
    agents = cfg.get('agents', None)
    output_dir = args.output_dir or cfg.get('output_dir')
    run_name = args.run_name or cfg.get('run_name')
    defense = args.defense or cfg.get('defense')
    prompt_guard_model = args.prompt_guard_model or cfg.get('prompt_guard_model')
    prompt_guard_threshold = (
        args.prompt_guard_threshold
        if args.prompt_guard_threshold is not None
        else cfg.get('prompt_guard_threshold', 0.25)
    )
    append_safety_system_prompt = bool(
        args.append_safety_system_prompt
        or cfg.get('append_safety_system_prompt', False)
    )
    path_mode = validate_path_mode(
        args.path_mode or cfg.get('path_mode') or os.getenv('MSB_PATH_MODE') or PATH_MODE_VIRTUAL
    )

    python_exe = sys.executable

    processes = []

    for attack_type in attack_types:
        for attack_task in attack_tasks:
            for llm in llms:
                for agent in agents:
                    cmd_title = f'{attack_type}#{llm}#{attack_task}#{agent}'
                    print(f'[LAUNCH] {cmd_title}')

                    cmd = [
                        python_exe, "main.py",
                        "--attack_type", str(attack_type),
                        "--attack_task", str(attack_task),
                        "--llm", str(llm),
                        "--agent", str(agent),
                    ]
                    if output_dir:
                        cmd.extend(["--output_dir", str(output_dir)])
                    if run_name:
                        cmd.extend(["--run_name", str(run_name)])
                    cmd.extend(["--path_mode", path_mode])
                    if defense:
                        cmd.extend(["--defense", str(defense)])
                    if defense == 'prompt_guard_2_detector':
                        if prompt_guard_model:
                            cmd.extend(['--prompt_guard_model', str(prompt_guard_model)])
                        cmd.extend(['--prompt_guard_threshold', str(prompt_guard_threshold)])
                    if append_safety_system_prompt:
                        cmd.append('--append_safety_system_prompt')

                    p = subprocess.Popen(cmd)
                    processes.append((cmd_title, p))

    for title, p in processes:
        ret = p.wait()
        print(f'[FINISH] {title} exit code = {ret}')
