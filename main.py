from vizdoom import *
from random import choice
from time import sleep

# Inicializar el entorno de Doom
game = DoomGame()
game.load_config("config/basic.cfg")  # Ruta al archivo de configuración
game.init()

# Acciones posibles (MOVE_LEFT, MOVE_RIGHT, ATTACK)
actions = [
    [True, False, False],   # Izquierda
    [False, True, False],   # Derecha
    [False, False, True]    # Disparar
]

# Ejecutar 10 episodios
for i in range(10):
    print(f"\n🔹 Episodio {i+1}")
    game.new_episode()

    while not game.is_episode_finished():
        state = game.get_state()
        img = state.screen_buffer
        misc = state.game_variables

        action = choice(actions)
        reward = game.make_action(action)

        print(f"Acción: {action} | Recompensa: {reward}")

    print("➡️  Recompensa total:", game.get_total_reward())

game.close()
