
from tool_serialization import install
install()
from main_response_retry import install as install_main_response_retry
install_main_response_retry()
from guardian_collision_rpent import main

if __name__ == '__main__':
    main()
