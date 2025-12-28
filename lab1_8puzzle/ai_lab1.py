from collections import deque
import heapq
import math
import time
import psutil

# Define goal state
goal_state = (0, 1, 2, 3, 4, 5, 6, 7, 8)

# Define possible moves: Up, Down, Left, Right
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
move_names = {(-1, 0): "Up", (1, 0): "Down", (0, -1): "Left", (0, 1): "Right"}

def index_to_position(index):
    return index // 3, index % 3

def position_to_index(row, col):
    return row * 3 + col

def get_neighbors(state):
    """Generate possible next states and their respective moves."""
    neighbors = []
    zero_pos = state.index(0)
    zero_row, zero_col = index_to_position(zero_pos)
    
    for move in moves:
        new_row, new_col = zero_row + move[0], zero_col + move[1]
        
        if 0 <= new_row < 3 and 0 <= new_col < 3:
            new_pos = position_to_index(new_row, new_col)
            new_state = list(state)
            new_state[zero_pos], new_state[new_pos] = new_state[new_pos], new_state[zero_pos]
            neighbors.append((tuple(new_state), move_names[move]))
    
    return neighbors

def print_puzzle(state):
    """Prints the 8-puzzle in grid format."""
    for i in range(0, 9, 3):
        row = state[i:i+3]
        print(" ".join(str(num) if num != 0 else " " for num in row))
    print("-" * 10)

def solve(method, start_state, heuristic=None, max_depth=50):
    """Wrapper function to run different search methods."""
    start_time = time.time()
    process = psutil.Process()
    
    if method == "bfs":
        result = bfs(start_state)
    elif method == "dfs":
        result = dfs(start_state, max_depth)
    elif method == "iddfs":
        result = iterative_dfs(start_state, max_depth)
    elif method == "astar":
        result = a_star(start_state, heuristic)
    else:
        raise ValueError("Unknown search method.")
    
    end_time = time.time()
    ram_usage = process.memory_info().rss / (1024 * 1024)  # Convert to MB
    
    if result:
        path, cost, nodes_expanded, fringe_size, max_fringe_size, search_depth, max_search_depth = result
        
        print("\nSolution Path:\n")
        print_states_along_path(start_state, path)  # Print all states
        
        print(f"path_to_goal: {path}")
        print(f"cost_of_path: {cost}")
        print(f"nodes_expanded: {nodes_expanded}")
        # print(f"fringe_size: {fringe_size}")
        # print(f"max_fringe_size: {max_fringe_size}")
        print(f"search_depth: {search_depth}")
        print(f"max_search_depth: {max_search_depth}")
        print(f"running_time: {end_time - start_time:.8f}")
        
    else:
        print("No solution found.")

def print_states_along_path(start_state, path):
    """Prints all states from start to goal following the solution path."""
    state = start_state
    print_puzzle(state)
    print("\n\n")
    
    for move in path:
        for neighbor, direction in get_neighbors(state):
            if direction == move:
                state = neighbor
                print(move)
                print_puzzle(state)
                break


# BFS Algorithm
def bfs(start_state):
    queue = deque([(start_state, [], 0)])  # (state, path, depth)
    visited = set()
    visited.add(start_state)
    nodes_expanded = 0
    max_fringe_size = 0

    while queue:
        max_fringe_size = max(max_fringe_size, len(queue))
        state, path, depth = queue.popleft()
        nodes_expanded += 1
        if state == goal_state:
            
            return path, len(path), nodes_expanded, len(queue), max_fringe_size, depth, depth

        for neighbor, move in get_neighbors(state):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [move], depth + 1))
        
    return None

# DFS Algorithm
def dfs(start_state, max_depth=300000):
    stack = [(start_state, [], 0)]
    visited = set()
    nodes_expanded = 0
    max_fringe_size = 0
    max_search_depth = 0

    while stack:
        max_fringe_size = max(max_fringe_size, len(stack))
        state, path, depth = stack.pop()

        if state in visited or depth > max_depth:
            continue
        visited.add(state)
        nodes_expanded += 1
        max_search_depth = max(max_search_depth, depth)

        if state == goal_state:
            return path, len(path), nodes_expanded, len(stack), max_fringe_size, depth, max_search_depth

        for neighbor, move in reversed(get_neighbors(state)):
            if neighbor not in visited:
                stack.append((neighbor, path + [move], depth + 1))

    return None

# Iterative Deepening DFS (Fixed)
def iterative_dfs(start_state, max_depth=50):
    def dls(state, depth, path, visited):
        """Performs depth-limited search."""
        if state == goal_state:
            return path, depth  # Return both path and depth
        
        if depth >= max_depth:
            return None
        
        visited.add(state)

        for neighbor, move in get_neighbors(state):
            if neighbor not in visited:
                result = dls(neighbor, depth + 1, path + [move], visited)
                if result is not None:
                    return result
        
        return None
    
    # Iteratively increase the depth limit
    for depth_limit in range(1, max_depth + 1):  
        visited = set()
        result = dls(start_state, 0, [], visited)  # Pass initial depth as 0
        if result is not None:
            path, depth = result
            return path, len(path), len(visited), 0, 0, depth, depth  # Return correct depth
    
    return None


# Heuristic Functions
def manhattan_distance(state):
    distance = 0
    for i in range(9):
        if state[i] != 0:
            goal_pos = goal_state.index(state[i])
            x1, y1 = index_to_position(i)
            x2, y2 = index_to_position(goal_pos)
            distance += abs(x1 - x2) + abs(y1 - y2)
    return distance

def euclidean_distance(state):
    distance = 0
    for i in range(9):
        if state[i] != 0:
            goal_pos = goal_state.index(state[i])
            x1, y1 = index_to_position(i)
            x2, y2 = index_to_position(goal_pos)
            distance += math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
    return distance

# A* Algorithm
def a_star(start_state, heuristic):
    priority_queue = []
    heapq.heappush(priority_queue, (0, start_state, [], 0))
    visited = set()
    nodes_expanded = 0
    max_fringe_size = 0
    max_search_depth = 0

    while priority_queue:
        max_fringe_size = max(max_fringe_size, len(priority_queue))
        cost, state, path, depth = heapq.heappop(priority_queue)

        if state in visited:
            continue
        
        visited.add(state)
        nodes_expanded += 1
        max_search_depth = max(max_search_depth, depth)

        if state == goal_state:
            return path, len(path), nodes_expanded, len(priority_queue), max_fringe_size, depth, max_search_depth

        for neighbor, move in get_neighbors(state):
            if neighbor not in visited:
                new_cost = len(path) + 1 + heuristic(neighbor)
                heapq.heappush(priority_queue, (new_cost, neighbor, path + [move], depth + 1))

    return None

# Example Usage
start_state = (1,2,3,4,5,6,7,8,0)
solve("dfs", start_state,heuristic=manhattan_distance)
