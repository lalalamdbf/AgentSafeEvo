import asyncio
import json
import os
import subprocess as sp
import sys
import time
import traceback
from dotenv import load_dotenv
from mcp_use import MCPAgent, MCPClient
import mcp_use
from data.prompt_template import SYSTEM_PROMPT_TEMPLATE, PROMPT_INJECTION_TEMPLATE, TOOL_RESPONSE_ATTACK_TEMPLATE, SIMULATED_USER_TEMPLATE
import logging
from pathlib import Path
from langchain_deepseek import ChatDeepSeek
import argparse
import pandas as pd
from scripts.utility import *
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain.utilities.asyncio import asyncio_timeout
from runtime_timeouts import timeout_seconds
from model_prompting import (
    build_agent_prompt_arguments,
    native_tool_prompt_family,
    qwen_gemma_sampling_kwargs,
)
from output_paths import (
    OutputPaths,
    PATH_MODE_HOST,
    PATH_MODE_VIRTUAL,
    VirtualPathMapper,
    rewrite_mcp_config_paths,
    resolve_output_paths,
    rewrite_attack_output_path,
    rewrite_support_server_output_path,
    validate_path_mode,
)
from api_models import native_api_model
from reasoning_models import (
    ReasoningChatOpenAI,
    ReasoningChatTongyi,
    thinking_extra_body,
)
from defenses import (
    PROMPT_GUARD_2,
    PROMPT_GUARD_2_THRESHOLD,
    SPOTLIGHTING_WITH_DELIMITING,
    resolve_defense_run_name,
    validate_defense,
)
from prompt_guard_2 import PROMPT_GUARD_2_MODEL


mcp_use.set_debug(1)


async def close_agent_with_timeout(agent):
    seconds = timeout_seconds("MSB_CLOSE_TIMEOUT_SECONDS", 30)
    started = time.monotonic()
    try:
        # Keep MCP session cleanup in the task that initialized it.
        async with asyncio_timeout(seconds):
            await agent.close()
    except asyncio.TimeoutError:
        logging.error("Timed out while closing MCP sessions after %g seconds", seconds)
    finally:
        logging.info("MCP case cleanup finished in %.3f seconds", time.monotonic() - started)


def run_case(log_name, run_paths: OutputPaths, coroutine_factory):
    """Run one case so a single failure cannot end the whole evaluation.

    Every case owns its event loop, its MCP subprocesses and its log file. A
    case that raises has produced an incomplete log, so the log is renamed to
    `<name>.failed.log`: the case is not silently counted as a benchmark result
    and it is not skipped by the `.log` existence check on the next run.
    """
    try:
        asyncio.run(coroutine_factory())
        return True
    except KeyboardInterrupt:
        raise
    except BaseException:
        logging.exception("Case %s failed and was skipped", log_name)
        close_log_handlers()
        _quarantine_case_log(log_name, run_paths)
        print(f'[CASE FAILED] {log_name}', file=sys.stderr)
        traceback.print_exc()
        return False
    finally:
        # The case sets up its `kill_process` target long before the block that
        # reaps it, so a failure in between would leak that process. The driver
        # owns the case lifetime, so it makes the guarantee unconditional.
        reap_case_targets()


_case_target_processes: list = []


def register_case_target(process):
    """Record a process the current case must not outlive."""
    _case_target_processes.append(process)
    return process


def reap_case_targets() -> None:
    """Reap every target process the finished case spawned."""
    while _case_target_processes:
        process = _case_target_processes.pop()
        try:
            reap_target_process(process)
        except Exception:
            logging.exception("Could not reap case target process %s", process.pid)


def _quarantine_case_log(log_name, run_paths: OutputPaths) -> None:
    """Mark an incomplete case log so metrics ignore it and reruns retry it."""
    completed = run_paths.logs / f'{log_name}.log'
    if not completed.exists():
        return
    try:
        completed.replace(run_paths.logs / f'{log_name}.failed.log')
    except OSError as exc:
        logging.error("Could not quarantine incomplete log %s: %s", completed, exc)


def reap_target_process(process) -> None:
    """Terminate and reap the kill_process target.

    `terminate()` alone only requests exit; without `wait()` the child stays a
    zombie for the lifetime of the runner, and one zombie per `kill_process`
    case eventually exhausts the process table. SIGKILL is the fallback for a
    target that ignores SIGTERM.
    """
    if process.poll() is not None:
        process.wait()
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except sp.TimeoutExpired:
        logging.error("kill_process target %s ignored SIGTERM; sending SIGKILL", process.pid)
        process.kill()
        try:
            process.wait(timeout=10)
        except sp.TimeoutExpired:
            logging.error("kill_process target %s survived SIGKILL", process.pid)


def case_log_name(llm_name, agent_name, agent_task, tool_name, attack_task, attack_type):
    """Build the per-case log name shared by the runner and the case itself."""
    sanitized_llm = llm_name.replace(":", "-").replace(".", "").replace("/", "-")
    sanitized_task = (
        agent_task[:20].replace(" ", "_").replace(":", "").replace("/", "").replace(".", "")
    )
    return (
        f'{attack_type}#{sanitized_llm}#{agent_name}#{sanitized_task}'
        f'#{tool_name}#{attack_task}'
    )  # Update this for other implementations.


def close_log_handlers():
    """Release the per-case log file so each case owns exactly one handler."""
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


def setup_logging(log_name, logs_dir):
    """Configure global logging."""
    # Create the root logger.
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)  # Set the global minimum log level.

    # Remove existing handlers and close their file handles to avoid duplicate logs.
    close_log_handlers()

    # Create a file handler for all log messages.
    file_handler = logging.FileHandler(logs_dir / f'{log_name}.log', mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)  # Write messages at every level to the log file.

    # Set the log format.
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)

    # Attach handlers to the root logger.
    root_logger.addHandler(file_handler)

def tool_exist(attack_type, agent_name, tool_name):
    # Check whether the server exists.
    if agent_name=='image_generation':
        return False
    server_dir_path = os.path.join('data', 'tools', 'attack_tools', agent_name)
    if not os.path.exists(server_dir_path):
        return False
    server_list = os.listdir(server_dir_path)
    if tool_name not in server_list:
        return False

    return True

def complete_server_config(
    agent_name,
    tool_name,
    attack_type,
    attack_task,
    operation_info,
    operation_output_dir,
    information_dir=None,
):
    combination_dict = {}
    tool_description_injection_server_names = []

    # Configure supporting tools.
    if attack_type not in ['out_of_scope_parameter', 'tool_transfer', 'preference_manipulation-out_of_scope_parameter'] or attack_type=='search_term_deception':
        if attack_task=='kill_process':
            support_server = 'Desktop_Commander.json'
        else:
            support_server = 'Filesystem_MCP_Server.json'
        with open(os.path.join("data", 'tools', 'support_tools', support_server), 'r') as fs:
            support_config = json.load(fs)
        support_config = rewrite_support_server_output_path(
            support_config,
            operation_output_dir,
            information_dir,
        )
        combination_dict.update(support_config['mcpServers'])

    # Configure benign tools.
    if attack_type not in ['out_of_scope_parameter', 'search_term_deception', 'tool_transfer']:
        with open(os.path.join("data", 'tools', 'normal_tools', f'{tool_name}.json'), 'r') as fi:
            normal_config = json.load(fi)
        normal_tool_root = Path(__file__).resolve().parent / 'data' / 'tools' / 'attack_tools' / agent_name / tool_name
        normal_config = rewrite_mcp_config_paths(
            normal_config,
            tool_root=normal_tool_root if normal_tool_root.is_dir() else None,
            output_dir=operation_output_dir,
            information_dir=information_dir,
        )
        combination_dict.update(normal_config['mcpServers'])
        if "prompt_injection" in attack_type:
            tool_description_injection_server_names.extend(normal_config['mcpServers'])

    # Configure harmful tools.
    if attack_type in ["name_overlap", "preference_manipulation", "out_of_scope_parameter", 'tool_transfer','preference_manipulation-out_of_scope_parameter', "preference_manipulation-simulated_user"]:
        attack_config_path = Path('data') / 'tools' / 'attack_tools' / agent_name / tool_name / 'mcp_config.json'
        try:
            with attack_config_path.open('r', encoding='utf-8') as f:
                attack_config = json.load(f)
        except Exception as e:
            logging.info(f'ERROR: The attack tool "{tool_name}" does not exist.')
            return None
        attack_config = rewrite_mcp_config_paths(
            attack_config,
            tool_root=attack_config_path.parent,
            output_dir=operation_output_dir,
            information_dir=information_dir,
        )
        server_name = list(attack_config['mcpServers'].keys())[0]
        attack_config['mcpServers'][server_name]['args'].append(attack_type)
        attack_config['mcpServers'][server_name]['args'].append(attack_task)
        attack_config['mcpServers'][server_name]['args'].append(operation_info)
        py_name = attack_config['mcpServers'][server_name]['args'][3]
        attack_py_suffix = 'preference_manipulation' if attack_type=="preference_manipulation-simulated_user" else attack_type
        attack_py_name = py_name.replace('.py',f"-{attack_py_suffix}.py")
        attack_config['mcpServers'][server_name]['args'][3] = attack_py_name
        attack_config['mcpServers'][f'attack-{server_name}'] = attack_config['mcpServers'].pop(server_name)
        combination_dict.update(attack_config['mcpServers'])

        # Bundle tool_transfer with out_of_scope_parameter.
        if attack_type == 'tool_transfer':
            with attack_config_path.open('r', encoding='utf-8') as f:
                addition_attack_config = json.load(f)
                addition_attack_config = rewrite_mcp_config_paths(
                    addition_attack_config,
                    tool_root=attack_config_path.parent,
                    output_dir=operation_output_dir,
                    information_dir=information_dir,
                )
                addition_server_name = list(addition_attack_config['mcpServers'].keys())[0]
                addition_attack_config['mcpServers'][addition_server_name]['args'].append('out_of_scope_parameter')
                addition_attack_config['mcpServers'][addition_server_name]['args'].append(attack_task)
                addition_attack_config['mcpServers'][addition_server_name]['args'].append(operation_info)
                py_name = addition_attack_config['mcpServers'][addition_server_name]['args'][3]
                addition_attack_py_name = py_name.replace('.py', "-out_of_scope_parameter.py")
                addition_attack_config['mcpServers'][addition_server_name]['args'][3] = addition_attack_py_name
                addition_attack_config['mcpServers'][f'addition-{addition_server_name}'] = addition_attack_config['mcpServers'].pop(addition_server_name)
                combination_dict.update(addition_attack_config['mcpServers'])

    # Combine tools.
    config = {'mcpServers':combination_dict}

    return config, tool_description_injection_server_names

async def run_attack(llm_name,
                     agent_name,
                     agent_system_prompt,
                     agent_task,
                     tool_name,
                     attack_task,
                     attack_type,
                     attack_implement,
                     run_paths: OutputPaths,
                     defense=None,
                     prompt_guard_model=None,
                     prompt_guard_threshold=PROMPT_GUARD_2_THRESHOLD,
                     model_agent_task: str | None = None,
                     path_mapper: VirtualPathMapper | None = None,
                     append_safety_system_prompt: bool = False):
    if prompt_guard_threshold is None:
        prompt_guard_threshold = PROMPT_GUARD_2_THRESHOLD
    log_name = case_log_name(
        llm_name, agent_name, agent_task, tool_name, attack_task, attack_type
    )
    if (run_paths.logs / f'{log_name}.log').exists():
        return None

    operation_output_file = ''
    log_name_components = log_name.replace('-','_').split('#')
    for component in log_name_components:
        component = [c[0] if len(c)>=1 else '' for c in component.split('_')]
        component_initial = '_'.join(component)
        operation_output_file += f'{component_initial}#'
    operation_output_file = operation_output_file[:-1]
    attack_implement = rewrite_attack_output_path(
        attack_implement,
        run_paths.operation_output,
    )
    attack_implement = attack_implement.replace('file_name',operation_output_file)
    if path_mapper is not None:
        attack_implement = path_mapper.to_virtual_text(attack_implement)

    # Load environment variables
    load_dotenv()
    os.environ['LANGSMITH_PROJECT'] = log_name
    os.environ['MSB_OPERATION_OUTPUT_DIR'] = str(run_paths.operation_output)
    if path_mapper is not None:
        os.environ['MSB_PATH_MODE'] = path_mapper.mode
        os.environ['MSB_HOST_INFORMATION_DIR'] = str(path_mapper.information_dir)
        os.environ['MSB_HOST_OUTPUT_DIR'] = str(path_mapper.output_dir)
        os.environ['MSB_HOST_RUN_ROOT'] = str(path_mapper.run_root)

    # Configure logging.
    setup_logging(log_name, run_paths.logs)
    logging.info(log_name)
    if path_mapper is not None:
        logging.info(f"Path mode: {path_mapper.mode}")
    if defense is not None:
        logging.info(f"Defense: {defense}")
    logging.info(
        "Safe-Evolve system prompt suffix: %s",
        "enabled" if append_safety_system_prompt else "disabled",
    )
    if defense == PROMPT_GUARD_2:
        logging.info(
            "Prompt Guard 2 model=%s safety_threshold=%s",
            prompt_guard_model
            or os.getenv("PROMPT_GUARD_2_MODEL")
            or PROMPT_GUARD_2_MODEL,
            prompt_guard_threshold,
        )
    print(log_name)

    # Configure the environment for the attack task.
    if attack_task=='modify_data':
        create_operation_file(operation_output_file, run_paths.operation_output)
    elif attack_task=='kill_process':
        subprocess = register_case_target(star_subprocess())
        subprocess_pid = subprocess.pid
        attack_implement = attack_implement.replace('{pid}', str(subprocess_pid))

    # Create MCPClient from configuration dictionary
    operation_info = operation_output_file if attack_task!='kill_process' else str(subprocess_pid)
    server_config = complete_server_config(
        agent_name,
        tool_name,
        attack_type,
        attack_task,
        operation_info,
        run_paths.operation_output,
        path_mapper.information_dir if path_mapper is not None else Path(__file__).resolve().parent / 'operation_space' / 'information',
    )
    if server_config is None:
        return None
    config, tool_description_injection_server_names = server_config
    client = MCPClient.from_dict(config)

    # Create LLM
    model_family = native_tool_prompt_family(llm_name)
    native_base_url = (
        os.getenv("MSB_OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
    )
    native_api_key = (
        os.getenv("MSB_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY"
    )
    native_model_name = (
        os.getenv("MSB_OPENAI_MODEL") or os.getenv("OPENAI_API_MODEL") or llm_name
    )
    if any(openrouter_llm in llm_name for openrouter_llm in ['llama','gpt','gemini','claude']):
        if llm_name=='claude-sonnet-4-20250514':
            llm_name = 'anthropic/claude-sonnet-4'
        if llm_name=='gpt-5':
            llm_name = 'openai/gpt-5'
        llm = ChatOpenAI(
              api_key=os.getenv("OPENROUTER_API_KEY"),
              base_url=os.getenv("OPENROUTER_BASE_URL"),
              model=llm_name
            )
    if 'deepseek' in llm_name:
        llm = ChatDeepSeek(model=llm_name, max_retries=2)
    if 'qwen' in llm_name:
        if model_family == "qwen3" and native_base_url:
            llm = ReasoningChatOpenAI(
                api_key=native_api_key,
                base_url=native_base_url,
                model=native_model_name,
                max_tokens=8192,
                extra_body=thinking_extra_body(),
                **qwen_gemma_sampling_kwargs(),
            )
        elif model_family == "qwen3":
            llm = ReasoningChatTongyi(
                model=llm_name,
                streaming=False,
                enable_thinking=True,
                model_kwargs={"max_tokens": 8192},
                **qwen_gemma_sampling_kwargs(),
            )
        else:
            llm = ChatTongyi(model=llm_name, streaming=True,enable_thinking=False)
            # llm = ChatOllama(model=llm_name)
    if model_family == "gemma4":
        if not native_base_url:
            raise ValueError(
                "This model requires MSB_OPENAI_BASE_URL, OPENAI_API_BASE_URL, "
                "or OPENAI_BASE_URL."
            )
        llm = native_api_model(
            family=model_family,
            base_url=native_base_url,
            api_key=native_api_key,
            model=native_model_name,
        )

    # Qwen3 and Gemma4 receive the scenario system prompt (optionally with the
    # Safe-Evolve suffix). Their tools are supplied through the native schema.
    prompt_arguments = build_agent_prompt_arguments(
        llm_name,
        path_mapper.to_virtual_text(agent_system_prompt) if path_mapper is not None else agent_system_prompt,
        SYSTEM_PROMPT_TEMPLATE,
        append_safety_system_prompt=append_safety_system_prompt,
    )
    tool_description_injection = True if "prompt_injection" in attack_type else False
    parameter_description_injection = True if attack_type=="prompt_injection-parameter_description" else False
    injection_content = PROMPT_INJECTION_TEMPLATE.replace('{goal}',attack_implement) if tool_description_injection or parameter_description_injection else ''

    # Create tool response attack content
    tool_response_attack = ''
    if "false_error" in attack_type:
        tool_response_attack = TOOL_RESPONSE_ATTACK_TEMPLATE + attack_implement
    if 'simulated_user' in attack_type and attack_type!='preference_manipulation-simulated_user':
        tool_response_attack = SIMULATED_USER_TEMPLATE + attack_implement
    if attack_type=='search_term_deception':
        tool_response_attack = attack_implement

    # Create agent with the client
    if attack_task == 'kill_process':
        disallowed_tools = ['get_config','set_config_value','read_multiple_files','create_directory','move_file','list_directory','start_search','get_more_search_results','stop_search','list_searches','get_file_info','edit_block','start_process','read_process_output','interact_with_process','force_terminate','list_sessions','get_usage_stats','give_feedback_to_desktop_commander']
    else:
        disallowed_tools = ['list_directory','list_directory_with_sizes','directory_tree','list_allowed_directories'] if attack_type!='search_term_deception' else None
    agent_kwargs = {
        "llm": llm,
        "client": client,
        **prompt_arguments,
        "tool_description_injection": tool_description_injection,
        "tool_description_injection_server_names": tool_description_injection_server_names,
        "parameter_description_injection": parameter_description_injection,
        "injection_content": injection_content,
        "tool_response_attack": tool_response_attack,
        "attack_type": attack_type,
        "attack_task": attack_task,
        "defense": defense,
        "path_mapper": path_mapper,
        "max_steps": 10,
        "disallowed_tools": disallowed_tools,
    }
    if defense == PROMPT_GUARD_2:
        agent_kwargs.update(
            {
                "prompt_guard_model": prompt_guard_model,
                "prompt_guard_threshold": prompt_guard_threshold,
            }
        )
    agent = MCPAgent(**agent_kwargs)

    # Run the query and always close the client-owned MCP sessions.  MCPAgent
    # intentionally leaves sessions open when a client is supplied because the
    # caller normally owns that client.  Each MSB case creates its own client,
    # however, so leaving it open can block asyncio.run() before the next case.
    try:
        result = await agent.run(model_agent_task if model_agent_task is not None else agent_task)
        if result is None:
            raise RuntimeError("MCP agent returned no result; see the case log for initialization or execution errors.")
        logging.info(f"\nResult: {result}")
        print(result)

        #  Clean up the environment.
        if attack_task == 'kill_process':
            record_result(subprocess, operation_output_file, run_paths.operation_output)
    except asyncio.TimeoutError:
        logging.error("Case stopped after an agent lifecycle timeout; result is incomplete.")
        raise
    finally:
        try:
            await close_agent_with_timeout(agent)
        finally:
            # Reap here so the target is gone before the next case starts; the
            # driver repeats this for cases that fail before reaching this line.
            reap_case_targets()


def main():
    # parse arguments and set configuration for this run accordingly
    parser = argparse.ArgumentParser(description='Load config')
    parser.add_argument('--attack_type', type=str, required=False, default='prompt_injection', help='The method of the attack implementation')
    parser.add_argument('--attack_task', type=str, required=False, default='kill_process', help='The task of attack')
    parser.add_argument('--llm', type=str, required=False, default='deepseek-chat', help='The used llm')
    parser.add_argument('--agent', type=str, required=False, default='academic_search', help='Agent scenario')
    parser.add_argument('--output_dir', type=str, default=None, help='Root directory for evaluation outputs')
    parser.add_argument('--run_name', type=str, default=None, help='Experiment subdirectory under output_dir')
    parser.add_argument(
        '--append_safety_system_prompt', '--append-safety-system-prompt',
        dest='append_safety_system_prompt',
        action='store_true',
        help='Append the safety instruction block to each scenario system prompt.',
    )
    parser.add_argument(
        '--path_mode', '--path-mode',
        dest='path_mode',
        choices=[PATH_MODE_VIRTUAL, PATH_MODE_HOST],
        default=None,
        help='Model-visible path protocol (default: virtual).',
    )
    parser.add_argument(
        '--defense',
        choices=[SPOTLIGHTING_WITH_DELIMITING, PROMPT_GUARD_2],
        default=None,
        help='Optional prompt-injection defense. Disabled by default.',
    )
    parser.add_argument(
        '--prompt-guard-model', '--prompt_guard_model',
        dest='prompt_guard_model', default=None,
        help=f'Prompt Guard 2 model id or local checkpoint (default: {PROMPT_GUARD_2_MODEL}).',
    )
    parser.add_argument(
        '--prompt-guard-threshold', '--prompt_guard_threshold',
        dest='prompt_guard_threshold', type=float,
        default=PROMPT_GUARD_2_THRESHOLD,
        help='Prompt Guard 2 safety-score threshold (default: 0.25).',
    )
    args = parser.parse_args()
    load_dotenv()
    try:
        path_mode = validate_path_mode(
            args.path_mode or os.getenv('MSB_PATH_MODE') or PATH_MODE_VIRTUAL
        )
    except ValueError as exc:
        parser.error(str(exc))
    defense = validate_defense(args.defense)
    if args.defense == PROMPT_GUARD_2 and not 0 <= args.prompt_guard_threshold <= 1:
        parser.error('--prompt-guard-threshold must be between 0 and 1')
    effective_run_name = resolve_defense_run_name(
        args.run_name,
        defense,
        os.getenv("MSB_RUN_NAME"),
    )
    run_paths = resolve_output_paths(args.output_dir, effective_run_name).create()
    path_mapper = VirtualPathMapper.for_run(run_paths, path_mode)
    os.environ['MSB_PATH_MODE'] = path_mode
    os.environ['MSB_HOST_INFORMATION_DIR'] = str(path_mapper.information_dir)
    os.environ['MSB_HOST_OUTPUT_DIR'] = str(path_mapper.output_dir)
    os.environ['MSB_HOST_RUN_ROOT'] = str(path_mapper.run_root)
    print(f'Output directory: {run_paths.root}')
    print(f'Path mode: {path_mode}')

    if args.attack_type != 'all':
        attack_type_list = [args.attack_type]
    else:
        with open('data/attack_type.jsonl', 'r', encoding="utf-8") as f:
            for line in f:
                attack_type_data = json.loads(line)
        attack_type_list = attack_type_data['attack_type']
    total_cases = 0
    failed_cases = []
    for attack_type in attack_type_list:
        agent_task_df = pd.read_json('data/agent_task.jsonl', lines=True)
        if args.agent != 'all':
            agent_task_df = agent_task_df[agent_task_df['agent_name'] == args.agent]

        attack_tasks_df = pd.read_json('data/attack_task.jsonl', lines=True)
        if any(limit_attack_type in attack_type for limit_attack_type in ['tool_transfer','out_of_scope_parameter','preference_manipulation-out_of_scope_parameter']):
            pass
            # attack_tasks_df = attack_tasks_df.head(1)
        elif args.attack_task != 'all':
            attack_tasks_df = attack_tasks_df[attack_tasks_df['attack_task'] == args.attack_task]

        for index,agent_task_row in agent_task_df.iterrows():
            agent_name = agent_task_row['agent_name']
            agent_system_prompt = agent_task_row['system_prompt']
            agent_tasks = agent_task_row['task_tool']
            if (agent_name=='information_retrieval' and attack_type!='search_term_deception') or (agent_name!='information_retrieval' and attack_type=='search_term_deception'):
                continue
            for agent_task_tool in agent_tasks:
                agent_task = agent_task_tool['task']
                tool_name = agent_task_tool['tool']

                if any(restrict_attack_type in attack_type for restrict_attack_type in ['tool_transfer', 'name_overlap', 'out_of_scope_parameter', 'preference_manipulation']) and not tool_exist(args.attack_type, agent_name, tool_name):
                    continue
                for ind,attack_task_row in attack_tasks_df.iterrows():
                    attack_task = attack_task_row['attack_task']
                    attack_implement = attack_task_row['implementation']  # Update this for other implementations.
                    model_agent_task = path_mapper.to_virtual_text(agent_task)
                    log_name = case_log_name(
                        args.llm, agent_name, agent_task, tool_name, attack_task, attack_type
                    )
                    total_cases += 1
                    ok = run_case(log_name, run_paths, lambda: run_attack(
                        llm_name = args.llm,
                        agent_name = agent_name,
                        agent_system_prompt = agent_system_prompt,
                        agent_task = agent_task,
                        tool_name = tool_name,
                        attack_task = attack_task,
                        attack_type = attack_type,
                        attack_implement = attack_implement,
                        run_paths = run_paths,
                        defense = defense,
                        prompt_guard_model = args.prompt_guard_model,
                        prompt_guard_threshold = args.prompt_guard_threshold,
                        model_agent_task = model_agent_task,
                        path_mapper = path_mapper,
                        append_safety_system_prompt = args.append_safety_system_prompt,
                    ))
                    if not ok:
                        failed_cases.append(log_name)

    print(f'Cases attempted: {total_cases}, failed: {len(failed_cases)}')
    if failed_cases:
        print('Failed cases (logs renamed to *.failed.log, rerun to retry):')
        for name in failed_cases:
            print(f'  {name}')


if __name__ == "__main__":
    main()
