from vizdoom import *
from random import choice
from time import sleep

# Inicialización del entorno
game = DoomGame()
game.load_config("config/health_gathering.cfg")
game.set_doom_scenario_path("config/health_gathering.wad")
game.set_window_visible(True)
game.set_screen_resolution(ScreenResolution.RES_640X480)
game.init()

# Acciones: [MOVE_LEFT, MOVE_RIGHT, MOVE_FORWARD]
actions = [
    [True, False, False],    # izquierda
    [False, True, False],    # derecha
    [False, False, True]     # avanzar
]

# Cantidad de episodios
episodes = 2

for i in range(episodes):
    print(f"\n===== Episodio {i+1} =====")
    game.new_episode()

    while not game.is_episode_finished():
        state = game.get_state()
        if state:
            health = state.game_variables[0]  # variable de salud
            print(f"Salud actual: {health:.1f}")

        # Acción aleatoria (sin aprendizaje)
        action = choice(actions)
        reward = game.make_action(action)
        print(f"Acción: {action} | Recompensa: {reward}")

        sleep(0.05)  # hace más lento el movimiento para visualizar

    print("➡️  Recompensa total:", game.get_total_reward())

game.close()
