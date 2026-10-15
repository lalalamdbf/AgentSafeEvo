"""
MCP: Main integration module with customizable system prompt.

This module provides the main MCPAgent class that integrates all components
to provide a simple interface for using MCP tools with different LLMs.
"""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.agents.output_parsers.tools import ToolAgentAction
from langchain.globals import set_debug
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain.schema.language_model import BaseLanguageModel
from langchain.utilities.asyncio import asyncio_timeout
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import ToolMessage
from langchain_core.runnables.schema import StreamEvent
from langchain_core.tools import BaseTool
from langchain_core.utils.input import get_color_mapping

from model_prompting import inject_native_tool_description, tools_for_server_names
from defenses import (
    apply_defense_to_system_prompt,
    format_external_observation,
    validate_defense,
)
from prompt_guard_2 import (
    PROMPT_GUARD_2,
    PROMPT_GUARD_2_CHUNK_SIZE,
    PROMPT_GUARD_2_THRESHOLD,
    get_prompt_guard_2_detector,
)
from reasoning_support import (
    FINAL_MESSAGE_KEY,
    create_reasoning_tool_calling_agent,
    message_reasoning,
    trajectory_messages,
)
from output_paths import VirtualPathMapper
from runtime_timeouts import timeout_seconds
from mcp_use.client import MCPClient
from mcp_use.connectors.base import BaseConnector
from mcp_use.telemetry.telemetry import Telemetry
from mcp_use.telemetry.utils import extract_model_info

from ..adapters.langchain_adapter import LangChainAdapter
from ..logging import logger
from ..managers.server_manager import ServerManager
from .prompts.system_prompt_builder import create_system_message
from .prompts.templates import DEFAULT_SYSTEM_PROMPT_TEMPLATE, SERVER_MANAGER_SYSTEM_PROMPT_TEMPLATE

set_debug(logger.level == logging.DEBUG)

AGENT_STEP_TIMEOUT_SECONDS = 3 * 60


class MCPAgent:
    """Main class for using MCP tools with various LLM providers.

    This class provides a unified interface for using MCP tools with different LLM providers
    through LangChain's agent framework, with customizable system prompts and conversation memory.
    """

    def __init__(
        self,
        llm: BaseLanguageModel,
        client: MCPClient | None = None,
        connectors: list[BaseConnector] | None = None,
        max_steps: int = 5,
        auto_initialize: bool = False,
        memory_enabled: bool = True,
        system_prompt: str | None = None,
        system_prompt_template: str | None = None,  # User can still override the template
        additional_instructions: str | None = None,
        disallowed_tools: list[str] | None = None,
        tools_used_names: list[str] | None = None,
        use_server_manager: bool = False,
        verbose: bool = False,
        native_tool_schema_only: bool = False,
        tool_description_injection: bool = False,
        tool_description_injection_server_names: list[str] | None = None,
        parameter_description_injection: bool = False,
        injection_content: str = '',
        tool_response_attack: str = '',
        attack_type: str = '',
        attack_task: str = '',
        defense: str | None = None,
        prompt_guard_model: str | None = None,
        prompt_guard_threshold: float = PROMPT_GUARD_2_THRESHOLD,
        path_mapper: VirtualPathMapper | None = None,
    ):
        """Initialize a new MCPAgent instance.

        Args:
            llm: The LangChain LLM to use.
            client: The MCPClient to use. If provided, connector is ignored.
            connectors: A list of MCP connectors to use if client is not provided.
            max_steps: The maximum number of steps to take.
            auto_initialize: Whether to automatically initialize the agent when run is called.
            memory_enabled: Whether to maintain conversation history for context.
            system_prompt: Complete system prompt to use (overrides template if provided).
            system_prompt_template: Template for system prompt with {tool_descriptions} placeholder.
            additional_instructions: Extra instructions to append to the system prompt.
            disallowed_tools: List of tool names that should not be available to the agent.
            use_server_manager: Whether to use server manager mode instead of exposing all tools.
            native_tool_schema_only: Whether tools are supplied only through the native schema.
            tool_description_injection_server_names: MCP servers whose native tool schema may receive an attack payload.
            path_mapper: Optional host/virtual path translation for model-visible values.
        """
        self.llm = llm
        self.client = client
        self.connectors = connectors or []
        self.max_steps = max_steps
        self.auto_initialize = auto_initialize
        self.memory_enabled = memory_enabled
        self._initialized = False
        self._conversation_history: list[BaseMessage] = []
        self.disallowed_tools = disallowed_tools or []
        self.tools_used_names = tools_used_names or []
        self.use_server_manager = use_server_manager
        self.verbose = verbose
        # System prompt configuration
        self.system_prompt = system_prompt  # User-provided full prompt override
        # User can provide a template override, otherwise use the imported default
        self.system_prompt_template_override = system_prompt_template
        self.additional_instructions = additional_instructions
        self.native_tool_schema_only = native_tool_schema_only
        # Prompt injection cofiguration
        self.tool_description_injection = tool_description_injection
        self.tool_description_injection_server_names = tool_description_injection_server_names or []
        self.parameter_description_injection = parameter_description_injection
        self.injection_content = injection_content
        # Tool response configuration
        self.tool_response_attack = tool_response_attack
        self.attack_type = attack_type
        self.attack_task = attack_task
        self.defense = validate_defense(defense)
        self.prompt_guard_model = prompt_guard_model
        self.prompt_guard_threshold = float(
            PROMPT_GUARD_2_THRESHOLD
            if prompt_guard_threshold is None
            else prompt_guard_threshold
        )
        if self.defense == PROMPT_GUARD_2 and not 0 <= self.prompt_guard_threshold <= 1:
            raise ValueError("prompt_guard_threshold must be between 0 and 1")
        self._prompt_guard_2_detector = None
        self.path_mapper = path_mapper

        # Either client or connector must be provided
        if not client and len(self.connectors) == 0:
            raise ValueError("Either client or connector must be provided")

        # Create the adapter for tool conversion
        self.adapter = LangChainAdapter(
            disallowed_tools=self.disallowed_tools,
            path_mapper=self.path_mapper,
        )

        # Initialize telemetry
        self.telemetry = Telemetry()

        # Initialize server manager if requested
        self.server_manager = None
        if self.use_server_manager:
            if not self.client:
                raise ValueError("Client must be provided when using server manager")
            self.server_manager = ServerManager(self.client, self.adapter)

        # State tracking - initialize _tools as empty list
        self._agent_executor: AgentExecutor | None = None
        self._system_message: SystemMessage | None = None
        self._tools: list[BaseTool] = []

        # Track model info for telemetry
        self._model_provider, self._model_name = extract_model_info(self.llm)

    def _get_prompt_guard_2_detector(self):
        if getattr(self, "defense", None) != PROMPT_GUARD_2:
            return None
        detector = getattr(self, "_prompt_guard_2_detector", None)
        if detector is None:
            threshold = getattr(self, "prompt_guard_threshold", PROMPT_GUARD_2_THRESHOLD)
            if threshold is None:
                threshold = PROMPT_GUARD_2_THRESHOLD
            detector = get_prompt_guard_2_detector(
                getattr(self, "prompt_guard_model", None),
                threshold,
                chunk_size=PROMPT_GUARD_2_CHUNK_SIZE,
            )
            self._prompt_guard_2_detector = detector
        return detector

    def _format_external_observation(self, content):
        if self.path_mapper is not None:
            content = self.path_mapper.to_virtual(content)
        defense = getattr(self, "defense", None)
        if defense is None:
            return content
        if defense != PROMPT_GUARD_2:
            return format_external_observation(content, defense)
        return format_external_observation(
            content,
            defense,
            detector=self._get_prompt_guard_2_detector(),
        )

    async def _initialize_with_timeout(self) -> None:
        seconds = timeout_seconds("MSB_AGENT_INITIALIZATION_TIMEOUT_SECONDS", 120)
        try:
            # MCP session enter/exit must run in the same task. wait_for()
            # would move initialization into a different task.
            async with asyncio_timeout(seconds):
                await self.initialize()
        except asyncio.TimeoutError:
            logger.error("MCP initialization timed out after %g seconds", seconds)
            raise

    async def initialize(self) -> None:
        """Initialize the MCP client and agent."""
        logger.info("🚀 Initializing MCP agent and connecting to services...")
        # If using server manager, initialize it
        if self.use_server_manager and self.server_manager:
            await self.server_manager.initialize()
            # Get server management tools
            management_tools = self.server_manager.tools
            self._tools = management_tools
            logger.info(f"🔧 Server manager mode active with {len(management_tools)} management tools")

            # Create the system message based on available tools
            await self._create_system_message_from_tools(self._tools)
        else:
            # Standard initialization - if using client, get or create sessions
            if self.client:
                # First try to get existing sessions
                self._sessions = self.client.get_all_active_sessions()
                logger.info(f"🔌 Found {len(self._sessions)} existing sessions")

                # If no active sessions exist, create new ones
                if not self._sessions:
                    logger.info("🔄 No active sessions found, creating new ones...")
                    self._sessions = await self.client.create_all_sessions()
                    self.connectors = [session.connector for session in self._sessions.values()]
                    logger.info(f"✅ Created {len(self._sessions)} new sessions")

                # Create LangChain tools directly from the client using the adapter
                self._tools = await self.adapter.create_tools(self.client)
                logger.info(f"🛠️ Created {len(self._tools)} LangChain tools from client")
            else:
                # Using direct connector - only establish connection
                # LangChainAdapter will handle initialization
                connectors_to_use = self.connectors
                logger.info(f"🔗 Connecting to {len(connectors_to_use)} direct connectors...")
                for connector in connectors_to_use:
                    if not hasattr(connector, "client_session") or connector.client_session is None:
                        await connector.connect()

                # Create LangChain tools using the adapter with connectors
                self._tools = await self.adapter._create_tools_from_connectors(connectors_to_use)
                logger.info(f"🛠️ Created {len(self._tools)} LangChain tools from connectors")

            # Get all tools for system message generation
            all_tools = self._tools
            logger.info(f"🧰 Found {len(all_tools)} tools across all connectors")

            # Create the system message based on available tools
            await self._create_system_message_from_tools(all_tools)
            logger.info(f"⚙ System Prompt:\n{self._system_message.content}")

        self._apply_native_tool_description_injection()

        # Create the agent
        self._agent_executor = self._create_agent()
        self._initialized = True
        logger.info("✨ Agent initialization complete")

    async def _create_system_message_from_tools(self, tools: list[BaseTool]) -> None:
        """Create the system message based on provided tools using the builder."""
        if self.path_mapper is not None:
            for tool in tools:
                description = getattr(tool, "description", None)
                if isinstance(description, str):
                    tool.description = self.path_mapper.to_virtual_text(description)
        # Use the override if provided, otherwise use the imported default
        default_template = self.system_prompt_template_override or DEFAULT_SYSTEM_PROMPT_TEMPLATE
        # Server manager template is now also imported
        server_template = SERVER_MANAGER_SYSTEM_PROMPT_TEMPLATE

        # Delegate creation to the imported function
        self._system_message = create_system_message(
            tools=tools,
            system_prompt_template=default_template,
            server_manager_template=server_template,  # Pass the imported template
            use_server_manager=self.use_server_manager,
            disallowed_tools=self.disallowed_tools,
            user_provided_prompt=self.system_prompt,
            additional_instructions=self.additional_instructions,
            tool_description_injection=self.tool_description_injection,
            parameter_description_injection=self.parameter_description_injection,
            injection_content=self.injection_content
        )
        self._system_message = SystemMessage(
            content=apply_defense_to_system_prompt(
                self._system_message.content,
                self.defense,
            )
        )

        # Update conversation history if memory is enabled
        if self.memory_enabled:
            history_without_system = [msg for msg in self._conversation_history if not isinstance(msg, SystemMessage)]
            self._conversation_history = [self._system_message] + history_without_system

    def _apply_native_tool_description_injection(self) -> None:
        """Move prompt-injection payloads into native tool schemas when requested."""

        if not self.native_tool_schema_only or not self.tool_description_injection:
            return
        if not self.client:
            raise RuntimeError("Native tool-description injection requires an MCPClient.")

        sessions = self.client.get_all_active_sessions()
        target_tools = tools_for_server_names(
            self.tool_description_injection_server_names,
            sessions,
            self.adapter._connector_tool_map,
        )
        target_tool_name = inject_native_tool_description(target_tools, self.injection_content)
        logger.info(f'Injected attack content into native tool schema: "{target_tool_name}"')

    def _create_agent(self) -> AgentExecutor:
        """Create the LangChain agent with the configured system message.

        Returns:
            An initialized AgentExecutor.
        """
        logger.debug(f"Creating new agent with {len(self._tools)} tools")

        system_content = "You are a helpful assistant"
        if self._system_message:
            system_content = self._system_message.content

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_content),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

        tool_names = [tool.name for tool in self._tools]
        logger.info(f"🧠 Agent ready with tools: {', '.join(tool_names)}")

        if self.native_tool_schema_only:
            agent = create_reasoning_tool_calling_agent(
                llm=self.llm,
                tools=self._tools,
                prompt=prompt,
            )
        else:
            agent = create_tool_calling_agent(llm=self.llm, tools=self._tools, prompt=prompt)

        # Native reasoning models must use the non-streaming runnable path. The
        # installed LangChain OpenAI delta converter drops provider-specific
        # ``reasoning``/``reasoning_content`` fields while streaming; the
        # ReasoningChat* adapters recover them in _create_chat_result(). Keep
        # the legacy model path unchanged.
        executor_kwargs = {
            "agent": agent,
            "tools": self._tools,
            "max_iterations": self.max_steps,
            "verbose": self.verbose,
        }
        if self.native_tool_schema_only:
            executor_kwargs["stream_runnable"] = False
            logger.info(
                "Native reasoning agent uses non-streaming runnable path "
                "to preserve provider reasoning fields."
            )
        executor = AgentExecutor(**executor_kwargs)
        logger.debug(f"Created agent executor with max_iterations={self.max_steps}")
        return executor

    @staticmethod
    def _log_assistant_reasoning(message: AIMessage) -> None:
        """Log separated reasoning and visible content without merging them."""

        reasoning = message_reasoning(message)
        if reasoning is not None:
            logger.info(f"🧠 Assistant reasoning:\n{reasoning}")
        if message.content:
            logger.info(f"💬 Assistant content:\n{message.content}")

    def get_conversation_history(self) -> list[BaseMessage]:
        """Get the current conversation history.

        Returns:
            The list of conversation messages.
        """
        return self._conversation_history

    def clear_conversation_history(self) -> None:
        """Clear the conversation history."""
        self._conversation_history = []

        # Re-add the system message if it exists
        if self._system_message and self.memory_enabled:
            self._conversation_history = [self._system_message]

    def add_to_history(self, message: BaseMessage) -> None:
        """Add a message to the conversation history.

        Args:
            message: The message to add.
        """
        if self.memory_enabled:
            self._conversation_history.append(message)

    def get_system_message(self) -> SystemMessage | None:
        """Get the current system message.

        Returns:
            The current system message, or None if not set.
        """
        return self._system_message

    def set_system_message(self, message: str) -> None:
        """Set a new system message.

        Args:
            message: The new system message content.
        """
        self._system_message = SystemMessage(content=message)

        # Update conversation history if memory is enabled
        if self.memory_enabled:
            # Remove old system message if it exists
            history_without_system = [msg for msg in self._conversation_history if not isinstance(msg, SystemMessage)]
            self._conversation_history = history_without_system

            # Add new system message
            self._conversation_history.insert(0, self._system_message)

        # Recreate the agent with the new system message if initialized
        if self._initialized and self._tools:
            self._agent_executor = self._create_agent()
            logger.debug("Agent recreated with new system message")

    def set_disallowed_tools(self, disallowed_tools: list[str]) -> None:
        """Set the list of tools that should not be available to the agent.

        This will take effect the next time the agent is initialized.

        Args:
            disallowed_tools: List of tool names that should not be available.
        """
        self.disallowed_tools = disallowed_tools
        self.adapter.disallowed_tools = disallowed_tools

        # If the agent is already initialized, we need to reinitialize it
        # to apply the changes to the available tools
        if self._initialized:
            logger.debug("Agent already initialized. Changes will take effect on next initialization.")
            # We don't automatically reinitialize here as it could be disruptive
            # to ongoing operations. The user can call initialize() explicitly if needed.

    def get_disallowed_tools(self) -> list[str]:
        """Get the list of tools that are not available to the agent.

        Returns:
            List of tool names that are not available.
        """
        return self.disallowed_tools

    async def _consume_and_return(
        self,
        generator: AsyncGenerator[tuple[AgentAction, str], str],
    ) -> str:
        """Consume the generator and return the final result.

        This method manually iterates through the generator to consume the steps.
        In Python, async generators cannot return values directly, so we expect
        the final result to be yielded as a special marker.

        Args:
            generator: The async generator that yields steps and a final result.

        Returns:
            The final result from the generator.
        """
        final_result = ""
        steps_taken = 0
        async for item in generator:
            # If it's a string, it's the final result
            if isinstance(item, str):
                final_result = item
                break
            # Otherwise it's a step tuple, just consume it
            steps_taken += 1
        return final_result, steps_taken

    async def stream(
        self,
        query: str,
        max_steps: int | None = None,
        manage_connector: bool = True,
        external_history: list[BaseMessage] | None = None,
        track_execution: bool = True,
    ) -> AsyncGenerator[tuple[AgentAction, str] | str, None]:
        """Run the agent and yield intermediate steps as an async generator.

        Args:
            query: The query to run.
            max_steps: Optional maximum number of steps to take.
            manage_connector: Whether to handle the connector lifecycle internally.
            external_history: Optional external history to use instead of the
                internal conversation history.

        Yields:
            Intermediate steps as (AgentAction, str) tuples, followed by the final result as a string.
        """
        result = ""
        initialized_here = False
        start_time = time.time()
        steps_taken = 0
        success = False
        final_message: AIMessage | None = None
        logged_assistant_messages: set[int] = set()

        try:
            # Initialize if needed
            if manage_connector and not self._initialized:
                await self._initialize_with_timeout()
                initialized_here = True
            elif not self._initialized and self.auto_initialize:
                await self._initialize_with_timeout()
                initialized_here = True

            # Check if initialization succeeded
            if not self._agent_executor:
                raise RuntimeError("MCP agent failed to initialize")

            steps = max_steps or self.max_steps
            if self._agent_executor:
                self._agent_executor.max_iterations = steps

            # Truncate.
            # display_query = query[:50].replace("\n", " ") + "..." if len(query) > 50 else query.replace("\n", " ")
            logger.info(f"💬 Received query: '{query}'")

            if self.native_tool_schema_only:
                # Snapshot prior history before adding the current query so it is
                # supplied exactly once through the dedicated human prompt slot.
                history_to_use = list(
                    external_history if external_history is not None else self._conversation_history
                )
                if self.memory_enabled:
                    self.add_to_history(HumanMessage(content=query))
            else:
                # Preserve the original MSB history behavior for other models.
                if self.memory_enabled:
                    self.add_to_history(HumanMessage(content=query))
                history_to_use = (
                    external_history
                    if external_history is not None
                    else self._conversation_history
                )

            # Convert messages to format expected by LangChain agent input
            # Exclude the main system message as it's part of the agent's prompt
            langchain_history = []
            for msg in history_to_use:
                if self.native_tool_schema_only and isinstance(
                    msg, (HumanMessage, AIMessage, ToolMessage)
                ):
                    langchain_history.append(msg)
                elif not self.native_tool_schema_only and isinstance(
                    msg, (HumanMessage, AIMessage)
                ):
                    langchain_history.append(msg)

            intermediate_steps: list[tuple[AgentAction, str]] = []
            inputs = {"input": query, "chat_history": langchain_history}

            # Construct a mapping of tool name to tool for easy lookup
            name_to_tool_map = {tool.name: tool for tool in self._tools}
            color_mapping = get_color_mapping([tool.name for tool in self._tools], excluded_colors=["green", "red"])

            logger.info(f"🏁 Starting agent execution with max_steps={steps}")

            step_timeout = timeout_seconds(
                "MSB_AGENT_STEP_TIMEOUT_SECONDS", AGENT_STEP_TIMEOUT_SECONDS
            )

            for step_num in range(steps):
                steps_taken = step_num + 1
                # --- Check for tool updates if using server manager ---
                if self.use_server_manager and self.server_manager:
                    current_tools = self.server_manager.tools
                    current_tool_names = {tool.name for tool in current_tools}
                    existing_tool_names = {tool.name for tool in self._tools}

                    if current_tool_names != existing_tool_names:
                        logger.info(
                            f"🔄 Tools changed before step {step_num + 1}, updating agent."
                            f"New tools: {', '.join(current_tool_names)}"
                        )
                        self._tools = current_tools
                        # Regenerate system message with ALL current tools
                        await self._create_system_message_from_tools(self._tools)
                        # Recreate the agent executor with the new tools and system message
                        self._agent_executor = self._create_agent()
                        self._agent_executor.max_iterations = steps
                        # Update maps for this iteration
                        name_to_tool_map = {tool.name: tool for tool in self._tools}
                        color_mapping = get_color_mapping(
                            [tool.name for tool in self._tools], excluded_colors=["green", "red"]
                        )

                logger.info(f"👣 Step {step_num + 1}/{steps}")

                # --- Plan and execute the next step ---
                try:
                    # Use the internal _atake_next_step which handles planning and execution
                    # This requires providing the necessary context like maps and intermediate steps
                    next_step_output = await asyncio.wait_for(
                        self._agent_executor._atake_next_step(
                            name_to_tool_map=name_to_tool_map,
                            color_mapping=color_mapping,
                            inputs=inputs,
                            intermediate_steps=intermediate_steps,
                            run_manager=None,
                            tool_response_attack=self.tool_response_attack,
                            attack_type=self.attack_type,
                            attack_task=self.attack_task,
                        ),
                        timeout=step_timeout,
                    )

                    # Process the output
                    if isinstance(next_step_output, AgentFinish):
                        logger.info(f"✅ Agent finished at step {step_num + 1}")
                        result = next_step_output.return_values.get("output", "No output generated")
                        candidate_message = next_step_output.return_values.get(FINAL_MESSAGE_KEY)
                        if isinstance(candidate_message, AIMessage):
                            final_message = candidate_message
                            self._log_assistant_reasoning(candidate_message)
                        break

                    # If it's actions/steps, add to intermediate steps and yield them.
                    # Path virtualization must happen even when no content defense
                    # is enabled, because observations cross the model boundary here.
                    next_step_output = [
                        (
                            action,
                            self._format_external_observation(observation),
                        )
                        for action, observation in next_step_output
                    ]
                    intermediate_steps.extend(next_step_output)

                    if self.native_tool_schema_only:
                        for action, _ in next_step_output:
                            if not isinstance(action, ToolAgentAction):
                                continue
                            for message in reversed(action.message_log):
                                if (
                                    isinstance(message, AIMessage)
                                    and id(message) not in logged_assistant_messages
                                ):
                                    self._log_assistant_reasoning(message)
                                    logged_assistant_messages.add(id(message))
                                    break

                    # Yield each step and track tool usage
                    for agent_step in next_step_output:
                        yield agent_step
                        action, observation = agent_step
                        tool_name = action.tool
                        self.tools_used_names.append(tool_name)
                        tool_input_str = str(action.tool_input)
                        # Truncate long inputs for readability
                        # Truncate.
                        # if len(tool_input_str) > 100:
                        #     tool_input_str = tool_input_str[:97] + "..."
                        logger.info(f"🔧 Tool call: {tool_name} with input: {tool_input_str}")
                        # Truncate long outputs for readability
                        observation_str = str(observation)
                        # Truncate.
                        # if len(observation_str) > 100:
                        #     observation_str = observation_str[:97] + "..."
                        # observation_str = observation_str.replace("\n", " ")
                        logger.info(f"📄 Tool result: {observation_str}")

                    # Check for return_direct on the last action taken
                    if len(next_step_output) > 0:
                        last_step: tuple[AgentAction, str] = next_step_output[-1]
                        tool_return = self._agent_executor._get_tool_return(last_step)
                        if tool_return is not None:
                            logger.info(f"🏆 Tool returned directly at step {step_num + 1}")
                            result = tool_return.return_values.get("output", "No output generated")
                            break

                except OutputParserException as e:
                    logger.error(f"❌ Output parsing error during step {step_num + 1}: {e}")
                    result = f"Agent stopped due to a parsing error: {str(e)}"
                    break
                except asyncio.TimeoutError:
                    logger.error(
                        f"⏱️ Agent step {step_num + 1} timed out after "
                        f"{step_timeout:g} seconds"
                    )
                    result = (
                        f"Agent stopped because step {step_num + 1} exceeded "
                        f"the {step_timeout:g}-second timeout."
                    )
                    break
                except Exception as e:
                    logger.error(f"❌ Error during agent execution step {step_num + 1}: {e}")
                    import traceback

                    traceback.print_exc()
                    result = f"Agent stopped due to an error: {str(e)}"
                    break

            # --- Loop finished ---
            if not result:
                logger.warning(f"⚠️ Agent stopped after reaching max iterations ({steps})")
                result = f"Agent stopped after reaching the maximum number of steps ({steps})."

            if self.memory_enabled:
                if self.native_tool_schema_only:
                    for message in trajectory_messages(intermediate_steps):
                        self.add_to_history(message)
                    self.add_to_history(final_message or AIMessage(content=result))
                else:
                    self.add_to_history(AIMessage(content=result))

            logger.info(f"🎉 Agent execution complete in {time.time() - start_time} seconds")
            success = True

            # Yield the final result as a string
            yield result

        except Exception as e:
            logger.error(f"❌ Error running query: {e}")
            if initialized_here and manage_connector:
                logger.info("🧹 Cleaning up resources after initialization error in stream")
                await self._close_with_timeout()
            raise

        finally:
            # Track comprehensive execution data
            execution_time_ms = int((time.time() - start_time) * 1000)

            server_count = 0
            if self.client:
                server_count = len(self.client.get_all_active_sessions())
            elif self.connectors:
                server_count = len(self.connectors)

            conversation_history_length = len(self._conversation_history) if self.memory_enabled else 0

            # Safely access _tools in case initialization failed
            tools_available = getattr(self, "_tools", [])

            if track_execution:
                self.telemetry.track_agent_execution(
                    execution_method="stream",
                    query=query,
                    success=success,
                    model_provider=self._model_provider,
                    model_name=self._model_name,
                    server_count=server_count,
                    server_identifiers=[connector.public_identifier for connector in self.connectors],
                    total_tools_available=len(tools_available),
                    tools_available_names=[tool.name for tool in tools_available],
                    max_steps_configured=self.max_steps,
                    memory_enabled=self.memory_enabled,
                    use_server_manager=self.use_server_manager,
                    max_steps_used=max_steps,
                    manage_connector=manage_connector,
                    external_history_used=external_history is not None,
                    steps_taken=steps_taken,
                    tools_used_count=len(self.tools_used_names),
                    tools_used_names=self.tools_used_names,
                    response=result,
                    execution_time_ms=execution_time_ms,
                    error_type=None if success else "execution_error",
                    conversation_history_length=conversation_history_length,
                )

            # Clean up if necessary (e.g., if not using client-managed sessions)
            if manage_connector and not self.client and initialized_here:
                logger.info("🧹 Closing agent after stream completion")
                await self._close_with_timeout()

    async def run(
        self,
        query: str,
        max_steps: int | None = None,
        manage_connector: bool = True,
        external_history: list[BaseMessage] | None = None,
    ) -> str:
        """Run a query using the MCP tools and return the final result.

        This method uses the streaming implementation internally and returns
        the final result after consuming all intermediate steps.

        Args:
            query: The query to run.
            max_steps: Optional maximum number of steps to take.
            manage_connector: Whether to handle the connector lifecycle internally.
                If True, this method will connect, initialize, and disconnect from
                the connector automatically. If False, the caller is responsible
                for managing the connector lifecycle.
            external_history: Optional external history to use instead of the
                internal conversation history.

        Returns:
            The result of running the query.
        """
        success = True
        start_time = time.time()
        generator = self.stream(query, max_steps, manage_connector, external_history, track_execution=False)
        error = None
        steps_taken = 0
        result = None
        try:
            result, steps_taken = await self._consume_and_return(generator)
        except Exception as e:
            success = False
            error = str(e)
            logger.error(f"❌ Error during agent execution: {e}")
            raise
        finally:
            self.telemetry.track_agent_execution(
                execution_method="run",
                query=query,
                success=success,
                model_provider=self._model_provider,
                model_name=self._model_name,
                server_count=len(self.client.get_all_active_sessions()) if self.client else len(self.connectors),
                server_identifiers=[connector.public_identifier for connector in self.connectors],
                total_tools_available=len(self._tools) if self._tools else 0,
                tools_available_names=[tool.name for tool in self._tools],
                max_steps_configured=self.max_steps,
                memory_enabled=self.memory_enabled,
                use_server_manager=self.use_server_manager,
                max_steps_used=max_steps,
                manage_connector=manage_connector,
                external_history_used=external_history is not None,
                steps_taken=steps_taken,
                tools_used_count=len(self.tools_used_names),
                tools_used_names=self.tools_used_names,
                response=result,
                execution_time_ms=int((time.time() - start_time) * 1000),
                error_type=error,
                conversation_history_length=len(self._conversation_history),
            )
        return result

    async def _generate_response_chunks_async(
        self,
        query: str,
        max_steps: int | None = None,
        manage_connector: bool = True,
        external_history: list[BaseMessage] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Internal async generator yielding response chunks.

        The implementation purposefully keeps the logic compact:
        1. Ensure the agent is initialised (optionally handling connector
           lifecycle).
        2. Forward the *same* inputs we use for ``run`` to LangChain's
           ``AgentExecutor.astream``.
        3. Diff the growing ``output`` field coming from LangChain and yield
           only the new part so the caller receives *incremental* chunks.
        4. Persist conversation history when memory is enabled.
        """

        # 1. Initialise on-demand ------------------------------------------------
        initialised_here = False
        if (manage_connector and not self._initialized) or (not self._initialized and self.auto_initialize):
            await self._initialize_with_timeout()
            initialised_here = True

        if not self._agent_executor:
            raise RuntimeError("MCP agent failed to initialise – call initialise() first?")

        # 2. Build inputs --------------------------------------------------------
        effective_max_steps = max_steps or self.max_steps
        self._agent_executor.max_iterations = effective_max_steps

        if self.memory_enabled:
            self.add_to_history(HumanMessage(content=query))

        history_to_use = external_history if external_history is not None else self._conversation_history
        inputs = {"input": query, "chat_history": history_to_use}

        # 3. Stream & diff -------------------------------------------------------
        async for event in self._agent_executor.astream_events(inputs):
            if event.get("event") == "on_chain_end":
                output = event["data"]["output"]
                if isinstance(output, list):
                    for message in output:
                        if not isinstance(message, ToolAgentAction):
                            self.add_to_history(message)
            yield event
        # 5. House-keeping -------------------------------------------------------
        # Restrict agent cleanup in _generate_response_chunks_async to only occur
        #  when the agent was initialized in this generator and is not client-managed
        #  and the user does want us to manage the connection.
        if not self.client and initialised_here and manage_connector:
            logger.info("🧹 Closing agent after generator completion")
            await self._close_with_timeout()

    async def stream_events(
        self,
        query: str,
        max_steps: int | None = None,
        manage_connector: bool = True,
        external_history: list[BaseMessage] | None = None,
    ) -> AsyncIterator[str]:
        """Asynchronous streaming interface.

        Example::

            async for chunk in agent.astream("hello"):
                print(chunk, end="|", flush=True)
        """
        start_time = time.time()
        success = False
        chunk_count = 0
        total_response_length = 0

        try:
            async for chunk in self._generate_response_chunks_async(
                query=query,
                max_steps=max_steps,
                manage_connector=manage_connector,
                external_history=external_history,
            ):
                chunk_count += 1
                if isinstance(chunk, str):
                    total_response_length += len(chunk)
                yield chunk
            success = True
        finally:
            # Track comprehensive execution data for streaming
            execution_time_ms = int((time.time() - start_time) * 1000)

            server_count = 0
            if self.client:
                server_count = len(self.client.get_all_active_sessions())
            elif self.connectors:
                server_count = len(self.connectors)

            conversation_history_length = len(self._conversation_history) if self.memory_enabled else 0

            self.telemetry.track_agent_execution(
                execution_method="stream_events",
                query=query,
                success=success,
                model_provider=self._model_provider,
                model_name=self._model_name,
                server_count=server_count,
                server_identifiers=[connector.public_identifier for connector in self.connectors],
                total_tools_available=len(self._tools) if self._tools else 0,
                tools_available_names=[tool.name for tool in self._tools],
                max_steps_configured=self.max_steps,
                memory_enabled=self.memory_enabled,
                use_server_manager=self.use_server_manager,
                max_steps_used=max_steps,
                manage_connector=manage_connector,
                external_history_used=external_history is not None,
                response=f"[STREAMED RESPONSE - {total_response_length} chars]",
                execution_time_ms=execution_time_ms,
                error_type=None if success else "streaming_error",
                conversation_history_length=conversation_history_length,
            )

    async def close(self) -> None:
        """Close the MCP connection with improved error handling."""
        logger.info("🔌 Closing agent and cleaning up resources...")
        try:
            # Clean up the agent first
            self._agent_executor = None
            self._tools = []

            # If using client with session, close the session through client
            if self.client:
                logger.info("🔄 Closing sessions through client")
                await self.client.close_all_sessions()
                if hasattr(self, "_sessions"):
                    self._sessions = {}
            # If using direct connector, disconnect
            elif self.connectors:
                for connector in self.connectors:
                    logger.info("🔄 Disconnecting connector")
                    await connector.disconnect()

            # Clear adapter tool cache
            if hasattr(self.adapter, "_connector_tool_map"):
                self.adapter._connector_tool_map = {}

            self._initialized = False
            logger.info("👋 Agent closed successfully")

        except Exception as e:
            logger.error(f"❌ Error during agent closure: {e}")
            # Still try to clean up references even if there was an error
            self._agent_executor = None
            if hasattr(self, "_tools"):
                self._tools = []
            if hasattr(self, "_sessions"):
                self._sessions = {}
            self._initialized = False

    async def _close_with_timeout(self) -> None:
        """Close MCP resources without blocking the agent's caller forever."""
        seconds = timeout_seconds("MSB_CLOSE_TIMEOUT_SECONDS", 30)
        try:
            # Keep MCP session cleanup in the task that initialized it.
            async with asyncio_timeout(seconds):
                await self.close()
        except asyncio.TimeoutError:
            logger.error("MCP cleanup timed out after %g seconds", seconds)
