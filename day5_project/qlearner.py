import random

goal = "G"
wall = -1
free_space = 0

class Environment:
    def __init__(self, grid):
        self.grid = grid
        self.score = 0

    def reset(self):
        self.score = 0
        return (0, 0)
    
    def actions(self, state):
        actions = []
        x = state[0]
        y = state[1]
        if x - 1 >= 0:
            actions.append("Up")
        if x + 1 < len(self.grid):
            actions.append("Down")
        if y - 1 >= 0:
            actions.append("Left")
        if y + 1 < len(self.grid[0]):
            actions.append("Right")
        return actions
    
    def step(self, state, action):
        goal_reached = False
        if action == "Up":
            new_state = (state[0] - 1, state[1])
        elif action == "Down":
            new_state = (state[0] + 1, state[1])
        elif action == "Left":
            new_state = (state[0], state[1] - 1)
        elif action == "Right":
            new_state = (state[0], state[1] + 1)

        if self.grid[new_state[0]][new_state[1]] == wall:
            new_state = state
            reward = -10

        elif self.grid[new_state[0]][new_state[1]] == goal:
            reward = 100
            goal_reached = True

        else:
            reward = -1

        self.score += reward
        return new_state, reward, goal_reached

def choose_action(state, env, q_table, epsilon=0.1):
    actions = env.actions(state)
    if random.random() < epsilon:
        return random.choice(actions)

    best_action = actions[0]
    best_value = q_table[(state, best_action)]

    for i in actions:
        value = q_table[(state, i)]
        if value > best_value:
            best_value = value
            best_action = i
    return best_action

grid = [
    [0, 0, 0, 0, 0],
    [0, -1, -1, 0, 0],
    [0, 0, 0, -1, 0],
    [0, -1, 0, 0, 0],
    [0, 0, 0, 0, "G"],
]

idxs = []

for i_idx, i in enumerate(grid):
    for j_idx, j in enumerate(i):
        if j != wall:
            idxs.append((i_idx, j_idx))

q_table = {}
actions_list = ["Up", "Down", "Left", "Right"]

for i in idxs:
    for j in actions_list:
        q_table[(i, j)] = 0

lr = 0.1
factor = 0.9
num = 0.1
ep_num = 10000
env = Environment(grid)

for k in range(ep_num):
    i = env.reset()
    done = False

    while not done:
        j = choose_action(i,env,q_table,num)
        next_state, reward, done = env.step(i,j)
        next_actions = env.actions(next_state)

        if next_actions:
            q_values = []
            for next_action in next_actions:
                q_value = q_table[(next_state, next_action)]
                q_values.append(q_value)
            max_next_q = max(q_values)
        else:
            max_next_q = 0

        current_q = q_table[(i, j)]

        new_q = current_q + lr * (reward+ factor * max_next_q- current_q)
        q_table[(i, j)] = new_q
        i = next_state

i = env.reset()
path = [i]
done = False
while not done:
    actions = env.actions(i)
    best_action = actions[0]
    best_value = q_table[(i, best_action)]

    for j in actions:
        value = q_table[(i, j)]
        if value > best_value:
            best_value = value
            best_action = j

    next_state, reward, done = env.step(i,best_action)

    path.append(next_state)
    i = next_state

print("\nPath:")

for i in path:
    print(i)

print("\nTotal steps:", len(path) - 1)