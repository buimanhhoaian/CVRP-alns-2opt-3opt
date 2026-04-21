import random
import math
import copy
import matplotlib.pyplot as plt
import json

# ======================
# LOAD DATA
# ======================
def load_json(file):
    with open(file) as f:
        data = json.load(f)

    coords = []
    demands = []

    for c in data["customers"]:
        coords.append((c["x"], c["y"]))
        demands.append(c["demand"])

    depot = coords[0]
    customers = coords[1:]
    cap = data.get("capacity", 200)

    return depot, customers, demands[1:], cap


# ======================
# DISTANCE
# ======================
def dist(a,b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def route_cost(route, depot, customers):
    cost = 0
    prev = depot
    for c in route:
        cost += dist(prev, customers[c])
        prev = customers[c]
    cost += dist(prev, depot)
    return cost

def total_cost(sol, depot, customers):
    return sum(route_cost(r, depot, customers) for r in sol)


# ======================
# INITIAL SOLUTION
# ======================
def initial_solution(customers, demands, cap):
    sol = []
    unvisited = list(range(len(customers)))

    while unvisited:
        route = []
        load = 0
        for c in unvisited[:]:
            if load + demands[c] <= cap:
                route.append(c)
                load += demands[c]
                unvisited.remove(c)
        sol.append(route)
    return sol


# ======================
# DESTROY + REPAIR
# ======================
def random_removal(solution, depot, customers, k):
    sol = copy.deepcopy(solution)
    removed = []

    for _ in range(k):
        r = random.choice(sol)
        if not r: continue
        c = random.choice(r)
        r.remove(c)
        removed.append(c)

    return sol, removed


def greedy_insertion(sol, removed, depot, customers, demands, cap):
    sol = copy.deepcopy(sol)

    for c in removed:
        best_cost = float('inf')
        best_r, best_pos = None, None

        for r in sol:
            if sum(demands[i] for i in r) + demands[c] > cap:
                continue

            for i in range(len(r)+1):
                temp = r[:]
                temp.insert(i, c)
                cost = route_cost(temp, depot, customers)

                if cost < best_cost:
                    best_cost = cost
                    best_r = r
                    best_pos = i

        if best_r is None:
            sol.append([c])
        else:
            best_r.insert(best_pos, c)

    return sol


# ======================
# LOCAL SEARCH
# ======================
def two_opt(route, depot, customers):
    best = route[:]
    improved = True

    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best)):
                if j - i == 1:
                    continue

                new = best[:]
                new[i:j] = reversed(best[i:j])

                if route_cost(new, depot, customers) < route_cost(best, depot, customers):
                    best = new
                    improved = True

    return best


def three_opt(route, depot, customers):
    best = route[:]
    improved = True

    while improved:
        improved = False
        for i in range(len(best)):
            for j in range(i+1, len(best)):
                for k in range(j+1, len(best)):
                    new = best[:i] + best[j:k] + best[i:j] + best[k:]

                    if route_cost(new, depot, customers) < route_cost(best, depot, customers):
                        best = new
                        improved = True
    return best


def apply_local_search_solution(solution, depot, customers, use_2opt, use_3opt):
    new_solution = []

    for route in solution:
        new_route = route[:]

        if use_2opt:
            temp = two_opt(new_route, depot, customers)
            if route_cost(temp, depot, customers) < route_cost(new_route, depot, customers):
                new_route = temp

        if use_3opt:
            temp = three_opt(new_route, depot, customers)
            if route_cost(temp, depot, customers) < route_cost(new_route, depot, customers):
                new_route = temp

        new_solution.append(new_route)

    return new_solution


# ======================
# ALNS
# ======================
def ALNS(depot, customers, demands, cap, iters=200, use_2opt=False, use_3opt=False):
    current = initial_solution(customers, demands, cap)
    best = copy.deepcopy(current)

    T = 100
    alpha = 0.995
    history = []

    for _ in range(iters):
        destroyed, removed = random_removal(current, depot, customers, 3)
        repaired = greedy_insertion(destroyed, removed, depot, customers, demands, cap)

        # LOCAL SEARCH (FIX CHUẨN)
        new_solution = apply_local_search_solution(repaired, depot, customers, use_2opt, use_3opt)

        # CHỈ GIỮ NẾU TỐT HƠN
        if total_cost(new_solution, depot, customers) < total_cost(repaired, depot, customers):
            repaired = new_solution

        cost_c = total_cost(current, depot, customers)
        cost_n = total_cost(repaired, depot, customers)

        if cost_n < cost_c or random.random() < math.exp((cost_c - cost_n)/T):
            current = repaired

        if cost_n < total_cost(best, depot, customers):
            best = repaired

        T *= alpha
        history.append(total_cost(best, depot, customers))

    return best, history


# ======================
# PLOT
# ======================
def plot_compare(init, best, depot, customers):
    fig, axes = plt.subplots(1, 2, figsize=(12,5))

    def draw(sol, ax, title):
        for r in sol:
            x = [depot[0]] + [customers[c][0] for c in r] + [depot[0]]
            y = [depot[1]] + [customers[c][1] for c in r] + [depot[1]]
            ax.plot(x, y, marker='o')

        ax.scatter(depot[0], depot[1], color='black', s=100)
        ax.set_title(title)

    draw(init, axes[0], "Before")
    draw(best, axes[1], "After")

    plt.show()


def plot_convergence(history):
    plt.figure()
    plt.plot(history)
    plt.title("Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.show()


# ======================
# COMPARE
# ======================
def compare_fixed(depot, customers, demands, cap):
    # 1. Chạy ALNS lấy gốc
    best_alns, _ = ALNS(depot, customers, demands, cap, iters=300)
    cost_base = total_cost(best_alns, depot, customers)
    
    # 2. Áp dụng 2-opt lên CHÍNH kết quả đó
    sol_2opt = apply_local_search_solution(best_alns, depot, customers, use_2opt=True, use_3opt=False)
    cost_2opt = total_cost(sol_2opt, depot, customers)
    
    # 3. Áp dụng 3-opt lên kết quả sau 2-opt
    sol_3opt = apply_local_search_solution(sol_2opt, depot, customers, use_2opt=False, use_3opt=True)
    cost_3opt = total_cost(sol_3opt, depot, customers)

    print(f"Gốc: {cost_base:.2f}")
    print(f"Sau 2-opt: {cost_2opt:.2f} (Phải <= Gốc)")
    print(f"Sau 3-opt: {cost_3opt:.2f} (Phải <= 2-opt)")

# ======================
# MAIN
# ======================
if __name__ == "__main__":
    depot, customers, demands, cap = load_json("data/r102.json")

    # Chạy hàm kiểm chứng mới của bạn
    compare_fixed(depot, customers, demands, cap)

    # Vẫn chạy ALNS đầy đủ để vẽ biểu đồ
    best, history = ALNS(depot, customers, demands, cap, iters=300, use_2opt=True, use_3opt=True)
    
    init = initial_solution(customers, demands, cap)
    plot_compare(init, best, depot, customers)
    plot_convergence(history)