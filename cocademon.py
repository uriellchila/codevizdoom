from vizdoom import *
from random import choice
from time import sleep

# Inicializar el entorno de Doom
game = DoomGame()
game.load_config("config/basic.cfg")
#game.set_doom_scenario_path("config/basic.wad")
game.init()

# Acciones disponibles: [MOVE_LEFT, MOVE_RIGHT, ATTACK]
actions = [
    [True, False, False],   # Mover izquierda
    [False, True, False],   # Mover derecha
    [False, False, True]    # Disparar
]

episodes = 5  # cantidad de episodios

for i in range(episodes):
    print(f"\n===== Episodio {i+1} =====")
    game.new_episode()

    while not game.is_episode_finished():
        state = game.get_state()

        if state:
            img = state.screen_buffer
            vars = state.game_variables  # salud, munición, etc.
            # Puedes imprimirlas si deseas ver evolución:
            # print("Variables del juego:", vars)

        # Acción aleatoria (el agente aún no aprende)
        action = choice(actions)
        reward = game.make_action(action)

        print(f"Acción: {action} | Recompensa: {reward}")
        sleep(0.05)  # velocidad de visualización

    print("Recompensa total:", game.get_total_reward())

game.close()
