
from board_policy import install
install()
from collision_guardian import ab_midpoint_board
ab_midpoint_board.TOP_ABOVE_TCP_M=.07
from contact_guard import install_worker
install_worker()
from collision_guardian.env_server import main
if __name__=='__main__':main()
