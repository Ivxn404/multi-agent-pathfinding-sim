import numpy as np, matplotlib.pyplot as plt, random, heapq, math
import time

# ====== Pathfinding Algorithms ======

def astar(grid, start, goal, obstacles, avoid):
    queue, came_from, cost_so_far = [], {start:None}, {start:0}
    heapq.heappush(queue, (0, start))
    N = grid.shape[0]
    while queue:
        _, node = heapq.heappop(queue)
        if node == goal: break
        for dx, dy in [(0,1),(1,0),(0,-1),(-1,0)]:
            nx, ny = node[0]+dx, node[1]+dy
            if (0 <= nx < N and 0 <= ny < N 
                and (nx,ny) not in obstacles 
                and (nx,ny) not in avoid):
                newcost = cost_so_far[node]+1
                if (nx,ny) not in cost_so_far or newcost<cost_so_far[(nx,ny)]:
                    cost_so_far[(nx,ny)] = newcost
                    came_from[(nx,ny)] = node
                    heapq.heappush(queue, (newcost + abs(nx-goal[0])+abs(ny-goal[1]), (nx,ny)))
    path, n = [], goal
    while n and n in came_from:
        path.append(n)
        n = came_from[n]
    return path[::-1] if path and path[0]==start else []

def rrt(grid, start, goal, obstacles, avoid, max_iters=300):
    N = grid.shape[0]
    points = {start: None}
    for _ in range(max_iters):
        if random.random()<0.15: pt=goal
        else: pt = (random.randint(0,N-1), random.randint(0,N-1))
        nearest = min(points, key=lambda p: abs(p[0]-pt[0])+abs(p[1]-pt[1]))
        step = (pt[0]-nearest[0], pt[1]-nearest[1])
        nxt = (nearest[0]+np.sign(step[0]), nearest[1]+np.sign(step[1]))
        if (0<=nxt[0]<N and 0<=nxt[1]<N and nxt not in obstacles and nxt not in avoid):
            points[nxt]=nearest
            if nxt == goal: break
    # Reconstruct path
    path, n = [], goal
    while n in points:
        path.append(n)
        n = points[n]
    return path[::-1] if path and path[0]==start else []

# ====== Agent and World Simulation ======

class Agent:
    def __init__(self, aid, start, goal, color, planner='astar'):
        self.id, self.pos, self.goal, self.done = aid, start, goal, False
        self.path, self.steps = [], 0
        self.color = color
        self.planner = planner

    def plan(self, grid, obstacles, avoid):
        if self.planner=='astar':
            self.path = astar(grid, self.pos, self.goal, obstacles, avoid)
        else:
            self.path = rrt(grid, self.pos, self.goal, obstacles, avoid)
        if not self.path: self.path=[self.pos]

    def move(self):
        if self.done or len(self.path)<2: return
        self.pos = self.path[1]
        self.path = self.path[1:]
        self.steps += 1
        if self.pos==self.goal: self.done=True

class World:
    def __init__(self, N=20, n_agents=5, planner='astar'):
        self.N = N
        self.grid = np.zeros((N,N))
        self.time = 0
        self.obstacles = set((random.randint(0,N-1),random.randint(0,N-1)) for _ in range(N//2))
        self.dynamic_obs = set()
        self.agents = []
        colors = plt.cm.get_cmap('tab10',n_agents)
        pos_taken = set(self.obstacles)
        for k in range(n_agents):
            while True:
                s = (random.randint(0,N-1), random.randint(0,N-1))
                g = (random.randint(0,N-1), random.randint(0,N-1))
                if s not in pos_taken and g not in pos_taken and s!=g:
                    break
            pos_taken.update([s,g])
            self.agents.append(Agent(k,s,g,colors(k),planner))

    def step(self):
        # Dynamic obstacles: randomly add/remove a few each step
        if random.random()<0.23:
            if len(self.dynamic_obs)<self.N//2:
                p = (random.randint(0,self.N-1), random.randint(0,self.N-1))
                if p not in self.obstacles: self.dynamic_obs.add(p)
        if random.random()<0.19 and self.dynamic_obs:
            self.dynamic_obs.pop()
        avoid = set(a.pos for a in self.agents)
        for agent in self.agents:
            agent.plan(self.grid, self.obstacles|self.dynamic_obs, avoid-{agent.pos})
        for agent in self.agents:
            if not agent.done:
                agent.move()
        self.time += 1

    def all_done(self):
        return all(a.done for a in self.agents)

# ====== Visualization ======

def viz_world(world, show_paths=True):
    N = world.N
    plt.clf()
    plt.xlim(-1,N), plt.ylim(-1,N)
    for o in world.obstacles:
        plt.plot(o[0],o[1],"sk",markersize=15, markerfacecolor="#212425")
    for o in world.dynamic_obs:
        plt.plot(o[0],o[1],"s",markersize=15, markerfacecolor="#bf3cff", markeredgecolor='#4f024f')
    for agent in world.agents:
        plt.plot(agent.goal[0], agent.goal[1], "*", color=agent.color, markersize=22, alpha=0.7)
        plt.plot(agent.pos[0], agent.pos[1], "o", color=agent.color, markersize=18)
        plt.text(agent.pos[0], agent.pos[1], str(agent.id), ha='center', va='center', fontsize=12, weight='bold', color='w')
        if show_paths and agent.path:
            px, py = zip(*agent.path)
            plt.plot(px,py,"--",color=agent.color, alpha=0.5)
    plt.title(f"Multi-Agent Pathfinding t={world.time} | Done: {sum(a.done for a in world.agents)}/{len(world.agents)}")
    plt.grid(True)
    plt.pause(0.35)

def main_sim(n_agents=7, planner="astar"):
    N = 22
    world = World(N, n_agents, planner)
    plt.ion()
    fig = plt.figure(figsize=(8,8))
    steps = 0
    while not world.all_done() and steps < 60:
        viz_world(world)
        world.step()
        steps += 1
    plt.ioff()
    # Show final stats
    finished = sum(a.done for a in world.agents)
    avg_steps = np.mean([a.steps for a in world.agents])
    print(f"\nAll done: {finished}/{len(world.agents)} agents reached goals.")
    print("Average agent steps:", round(avg_steps,2))
    print("Steps taken:", [a.steps for a in world.agents])
    plt.show()

if __name__ == "__main__":
    # Example: main_sim(n_agents=10, planner="astar") or planner="rrt"
    main_sim(n_agents=7, planner="astar")
