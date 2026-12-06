
from tool_serialization import install as install_tool_serialization
install_tool_serialization()
from guardian_runtime import install as install_guardian_runtime
install_guardian_runtime()
from contact_guard import install_agent
install_agent()
from bridge_handoff import install
install()
from terminal_agent_bridge import install_agent as install_terminal_agent
install_terminal_agent()
from benchmark_telemetry import install as install_benchmark_telemetry
install_benchmark_telemetry()
from main_response_retry import install as install_main_response_retry
install_main_response_retry()
from guardian_collision_rpent import main
if __name__=='__main__':main()
