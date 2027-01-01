#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Apr 27 21:04:33 2024

@author: chris
"""

from pacman_conf import PacmanConf, Pos
from ghost_agents import PacmanGhost, EdibleGhostBehaviors
from pacman_maps import board_cache, board_key
from pacman_display import BoardView
import random
import numpy as np
import copy
#import time
import numpy.matlib
from scipy.spatial.distance import cdist
import matplotlib.patches as mpatches
from typing import Optional, List



# The wall plane of feature_image, by board (see PacmanEnvironment._feature_base)
_FEATURE_BASES = board_cache()


class PacmanEnvironment:
    '''
    '''
    def __init__(self, config: PacmanConf, start_pacman_pos: Optional[Pos]=None, start_ghosts_pos: Optional[List[Pos]]=None):
        # Apply the config
        self.map = copy.deepcopy(config.playground)
        self.n_ghosts = config.n_ghosts
        self.ghost_aggressiveness_levels = config.ghost_aggressiveness_levels
        self.edible_ghosts_behavior = config.edible_ghosts_behavior
        self.n_power_cookies = config.n_power_cookies
        self.n_eaten_power_cookies = 0
        self.max_power_credit = config.max_power_credit
        self.eat_cookie_reward = config.eat_cookie_reward
        self.eat_power_cookie_reward = config.eat_power_cookie_reward
        self.cookie_reward_with_power = config.cookie_reward_with_power
        self.power_cookie_ghost_bonus = config.power_cookie_ghost_bonus
        self.eat_ghost_reward = config.eat_ghost_reward
        self.living_cost = config.living_cost
        self.lose_reward = config.lose_reward 
        self.win_reward = config.win_reward
        self.penalty_per_ghost = config.penalty_per_ghost
        self.ghost_respawn_delay = config.ghost_respawn_delay
        self.ghost_respawn_min_distance = config.ghost_respawn_min_distance
        self.ghost_keep_direction = config.ghost_keep_direction
        self.ghost_start = config.ghost_start
        self.ghost_respawn = config.ghost_respawn
        self.ghost_house_exit_prob = config.ghost_house_exit_prob
        self.pacman_blocks_door = config.pacman_blocks_door
        self.game = config.name
        assert self.ghost_start in ("random", "house"), "ghost_start must be 'random' or 'house'"
        assert self.ghost_respawn in ("random", "house"), "ghost_respawn must be 'random' or 'house'"
        if "house" in (self.ghost_start, self.ghost_respawn) and not self.map.house:
            raise ValueError("ghost_start or ghost_respawn is 'house' but the map has no ghost house"
                             " (cells with the value 2)")
        self._maze_distances = None # computed when first needed (see maze_distances())
        self.n_steps = 0
        self.cumulated_reward = 0.
        self.points = 0.
        self.end = False
        self.dead = False
        self.pacman_heading = None
        self.power_credit = 0 # Start with no power for eating ghost
        self.ghost_colors = ["red", "magenta", "skyblue", "darkorange"]
        self.dir = {'E': (0,1), 'N': (-1,0), 'W': (0,-1), 'S': (1,0)}
        self.actions = {'E': (0, (0,1)), #'East' is at index 0 and change position: i->i+0,  j->j+1
                        'N': (1, (-1,0)),
                        'W': (2, (0,-1)),
                        'S': (3, (1,0)),
                        'I': (4, (0, 0))} #'Idle' is at index 4 and change position: i->i+0,  j->j+0
        self.headings = {(0,1): 'E',
                         (-1,0): 'N',
                         (0,-1): 'W',
                         (1,0): 'S',
                         (0,0): None}
        self.invalid_action = -1
        self.game_over = False
        # Register the valid positions on the map
        self.valid_pos = list(self.map.rooms)
        self.cookies = []
        self.current_pacman_pos = None
        self.start_pacman_pos = None
        self.start_ghosts_pos = start_ghosts_pos
        self.visited_pos = None
        self.ghosts = None
        self.dead_ghosts = None
        self.house_ghosts = [] # Ghosts waiting in the ghost house (see ghost_start, ghost_respawn)
        self.last_eaten_cookie = {'pos': (0,0), 'power': False, 'steps': 0}
        self.power_cookies = None # Cookies that give power to eat ghost
        self.died_on_pacman_move = False # True if Pacman died by moving onto a ghost
        self.fill_map(start_pacman_pos, start_ghosts_pos)
        self.map_actions = np.array(self._init_map_actions())
        self.image_channels = 4 # RGB channels + 1
        # Random generator used only for drawing (see colormap()), so that displaying
        # a game does not change the random numbers used by the game itself
        self._display_rng = random.Random()

        
    @property
    def ghosts_come_back(self) -> bool:
        '''True if the eaten ghosts come back (game v2): the number of ghosts left at the end
        is then meaningless, the number of ghosts eaten is what tells how Pacman uses his power.'''
        return self.ghost_respawn == "house" or self.ghost_respawn_delay > 0

    def reset(self, pacman_start_pos: Optional[Pos]=None, ghosts_start_pos: Optional[List[Pos]]=None):
        self.n_steps = 0
        self.n_ghosts_eaten = 0   # ghosts eaten during the game (see ghosts_come_back)
        self.cumulated_reward = 0.
        self.end = False
        self.dead = False
        self.current_pacman_pos = None
        self.start_pacman_pos = None
        self.visited_pos = None
        self.pacman_heading = None
        self.power_credit = 0
        self.game_over = False
        self.n_eaten_power_cookies = 0
        self.died_on_pacman_move = False
        self.last_eaten_cookie = {'pos': (0,0), 'power': False, 'steps': 0}
        if ghosts_start_pos == None:
            ghosts_start_pos = self.start_ghosts_pos
        self.fill_map(pacman_start_pos, ghosts_start_pos)
        
    def fill_map(self, pacman_start_pos: Optional[Pos]=None, ghosts_start_pos: Optional[List[Pos]]=None):
        
        def add_cookies():
            self.cookies = list(self.map.rooms)
    
        def add_pacman(start_pacman_pos, start_ghosts_pos):
            #assert self.cookies != []
            while start_pacman_pos == None:
                start_pacman_pos = random.sample(list(self.valid_pos), 1)[0]
                if ghosts_start_pos != None and np.min(cdist([start_pacman_pos], ghosts_start_pos)) < 2:
                    start_pacman_pos = None
                elif (ghosts_start_pos == None and self.ghost_start == "house"
                      and np.min(cdist([start_pacman_pos], [self.map.house_door])) < 2):
                    start_pacman_pos = None # not at the door of the ghost house
            #assert start_pacman_pos in self.valid_pos
            self.current_pacman_pos = start_pacman_pos
            self.start_pacman_pos = start_pacman_pos
            self.visited_pos = set([start_pacman_pos])
            self.cookies.remove(start_pacman_pos) # Remove the cookie where pacman is
            
        def add_power_cookies_and_ghost(start_ghosts_pos):
            #assert self.start_pacman_pos != None
            # Place ghosts
            self.ghosts = []
            self.dead_ghosts = []
            self.house_ghosts = []
            ghosts_pos = []
            if start_ghosts_pos == None and self.ghost_start == "house":
                ghosts_pos = [self.house_cell(i) for i in range(self.n_ghosts)]
            elif start_ghosts_pos == None:
                while ghosts_pos == []:
                    ghosts_pos = random.sample(self.cookies, self.n_ghosts)
                    if np.min(cdist([self.start_pacman_pos], ghosts_pos)) < 2:
                        ghosts_pos = []    
            else:
                ghosts_pos = start_ghosts_pos
            for i, pos in enumerate(ghosts_pos):
                color = self.ghost_colors[i]
                aggressiveness = self.ghost_aggressiveness_levels[i]
                edible_ghost_behavior = self.edible_ghosts_behavior[i]
                self.ghosts.append(PacmanGhost(self.map, pos, aggressiveness,
                                               id=i, color=color,
                                               edible_ghost_behavior=edible_ghost_behavior))
            if start_ghosts_pos == None and self.ghost_start == "house":
                self.house_ghosts, self.ghosts = self.ghosts, []
            # Place power cookies (replace normal cookies by power cookies)
            self.power_cookies = random.sample(self.cookies, 1) # Place the first power cookie
            self.cookies.remove(self.power_cookies[-1]) # "normal cookies" are replaced by "power cookies"
            n_power_cookies =  self.n_power_cookies - 1
            while n_power_cookies != 0:
                dist = cdist(self.power_cookies, self.cookies)
                dmin = np.min(dist, axis=0)
                farest_pos = self.cookies[np.argmax(dmin)]
                dist = cdist([farest_pos], self.cookies)
                dmax = np.max(dist)
                dist += dmax
                w = 1.0/dist
                p = w/np.sum(w)
                power_cookie_pos = random.choices(self.cookies, k=1, weights=p[0])[0]
                self.power_cookies.append(power_cookie_pos)
                self.cookies.remove(power_cookie_pos)
                n_power_cookies -= 1

        # Place all objects on the map. order is important:
        # 1st: all cookies
        # 2nd: Pacman
        # 3rd: Ghost and power cookies
        add_cookies()
        add_pacman(pacman_start_pos, ghosts_start_pos)
        add_power_cookies_and_ghost(ghosts_start_pos)
    
    def _eat_cookie(self):
        '''
        If at the position 'pos' there is a cookie (with power or not) eat it.
        '''
        pos = self.current_pacman_pos
        reward = 0

        if pos in self.cookies:
            self.last_eaten_cookie = {'pos': pos, 'power': False, 'steps': self.n_steps}
            self.cookies.remove(pos)
            if self.power_credit == 0 or self.n_ghosts_in_game == 0 or self.cookie_reward_with_power:
                # Eating a cookie gives a positive reward only if
                # Pacman has no power or if he has power but there is no more ghost to eat
                # (always with cookie_reward_with_power)
                reward = self.eat_cookie_reward
        elif pos in self.power_cookies:
            self.last_eaten_cookie = {'pos': pos, 'power': True, 'steps': self.n_steps}
            self.power_cookies.remove(pos)
            self.n_eaten_power_cookies += 1
            if self.n_ghosts_in_game == 0:
                # When there is no giost left then eating a power cookie is
                # the same as eating a normal cookie
                reward = self.eat_cookie_reward
            elif not self.power_cookie_ghost_bonus:
                reward = self.eat_power_cookie_reward
            else:
                # The benefit of eating a power cookie decreases wrt the
                # current power credit pacman owns
                benefit = 1.0 - (float(self.power_credit) / float(self.max_power_credit))
                # The benefit of eating a power cookie is bigger the closer a ghost is
                min_dist = np.inf
                for ghost in self.ghosts + self.house_ghosts:
                    dist = cdist(np.asarray(self.current_pacman_pos).reshape((1,2)),
                                 np.asarray(ghost.pos).reshape((1,2)),
                                 metric='cityblock')[0][0]
                    #assert dist >= 1.0
                    if dist < 1.0:
                        print(f"BUG!!! Ghost ID: {ghost.id}. Ghost pos: {ghost.pos}. Pacman pos: {self.current_pacman_pos}. Power: {self.power_credit}. Steps: {self.n_steps}. dist: {dist}")
                        dist = 1.0
                    if dist < min_dist:
                        min_dist = dist
                    #assert min_dist >= 1.0
                benefit *= float(self.max_power_credit) / min_dist
                reward = self.eat_power_cookie_reward * benefit
                #print(f"min_dist: {min_dist}, benefit: {benefit}, reward: {reward}")
            self.power_credit = self.max_power_credit # Gain power credit for eating ghost
        if len(self.cookies) + len(self.power_cookies) == 0:
            reward += self.win_reward + (self.penalty_per_ghost * self.n_ghosts_in_game)
            self.end = True
        return reward
        
    def _check_collision(self, ghost):
        reward = 0
        if self.current_pacman_pos == ghost.pos:
            # Collision between pacman and a ghost
            if self.power_credit != 0:
                # Pacman eats the ghost
                self.ghosts.remove(ghost)
                self.n_ghosts_eaten += 1
                ghost.eaten_at = self.n_steps
                ghost.eaten_pos = tuple(int(c) for c in ghost.pos)
                if self.ghost_respawn == "house":
                    # Back to the ghost house at once (visible there)
                    ghost.pos = self.house_cell(ghost.id)
                    ghost.heading = None
                    self.house_ghosts.append(ghost)
                    self.house_ghosts.sort(key=lambda g: g.id)
                else:
                    self.dead_ghosts.append(ghost)
                reward = self.eat_ghost_reward
            else:
                # The ghost eats pacman
                self.dead = True
                self.end = True
                reward = self.lose_reward
        return reward
        
    def _eat_ghost(self):
        reward = 0
        ghosts = [ghost for ghost in self.ghosts]
        for ghost in ghosts:
            reward += self._check_collision(ghost)
            if self.dead:
                # The ghost eats pacman
                break
        return reward       
    
    def _init_map_actions(self):
        '''
        Build a map, where the 2 first dimensions stores the valid
        position and the 3rd dimension stores the position after
        each of the different actions.
        '''
        map_actions = []
        
        def valid_neighbor(i, j):
            '''
            Return False if the neigbor cell is a wall
            '''
            if (i, j) in self.map.walls:
                return False
            return True

        for i in range(self.map.rows):
            map_actions.append([])
            for j in range(self.map.columns):
                map_actions[i].append([])
                for (idx, (d_i, d_j)) in self.actions.values():
                    map_actions[i][j].append([])
                    if (i, j) in self.valid_pos:
                        new_i, new_j = i+d_i, j+d_j
                        if valid_neighbor(new_i, new_j):
                            map_actions[i][j][idx] = (new_i, new_j)
                        else:
                            # Hit a wall => stay at the same position
                            map_actions[i][j][idx] = (i, j)
                    else:
                        map_actions[i][j][idx] = (-1, -1)
         
        return map_actions
            
    def _update_pacman_pos(self, action):
        '''
        return the new position once 'action' is performed in position 'pos'.
        e.g. Let's say pos = (1,1) and action is 'E'. Then if there is no wall
        on the east side the return position is (1,2). If there is a wall then
        the return position is (1,1).
        
        '''
        reward = 0
        if self.power_credit == 0 or self.n_ghosts_in_game == 0:
            # Small cost of living (encourage to move and eat cookies)
            reward = self.living_cost
        
        (i,j) = self.current_pacman_pos
        
        #print(f"_update_pacman_pos({action})")
        action_idx = self.actions[action][0]
        new_pos = self.map_actions[i, j, action_idx]
        heading = self.heading(self.current_pacman_pos, new_pos)
        self.pacman_heading = heading
        new_pos = tuple(new_pos)
        self.visited_pos.add(new_pos)
        
        if ((self.power_credit != 0 or self.n_ghosts_in_game == 0)
            and self.current_pacman_pos == new_pos):
                # Discourage pacman to stay still when he has the power to eat
                # ghosts or when there is no ghost left
                reward = self.living_cost * 5
            
        self.current_pacman_pos = new_pos
        self.power_credit = max(0, self.power_credit - 1) # Decrease the power credit by 1 at each move
        
        reward += self._eat_ghost() # Eat a ghost if has power otherwise die
        self.died_on_pacman_move = self.dead # Pacman moved onto a ghost while having no power
        if self.dead == False:
            reward += self._eat_cookie() # eat a cookie is there is one
        return reward

    def _move_ghost(self, ghost):
        ghost.move(self)
        reward = self._check_collision(ghost)
        return reward

    def heading(self, current_pos, next_pos):
        h = tuple(next_pos - current_pos)
        return self.headings[h]
        
    def step(self, action):
        self.n_steps += 1
        reward = 0
        if self.ghost_respawn_delay > 0:
            self._respawn_ghosts()
        if self.house_ghosts:
            reward = self._release_ghosts()
            if self.end:                   # Pacman was on the door
                self.cumulated_reward += reward
                return reward
        #assert self.end == False
        # Update ghosts ages
        for ghost in self.ghosts:
            assert ghost not in self.dead_ghosts
            ghost.age += 1
            # The ghost with id 0 is updated before Pacman
            if ghost.id == 0:
                reward = self._move_ghost(ghost)
                if self.end == True:
                    self.cumulated_reward += reward
                    return reward
        # Then Pacman move to a new position
        reward += self._update_pacman_pos(action)
        if self.end == True:
            self.cumulated_reward += reward
            return reward
        # A ghost that moves onto Pacman when he has power is removed from this list during the loop,
        # and the next ghost then misses its move. This never happens in the games (a fleeing ghost
        # does not go to Pacman's cell), but it can happen in the simulations of a search with a
        # learned ghost model. The C++ engine does the same, and the results of the searches were
        # measured with it: change both together, and measure again.
        for ghost in self.ghosts:
            assert ghost not in self.dead_ghosts
            if ghost.id == 0:
                continue
            reward += self._move_ghost(ghost)
            if self.end == True:
                break
        
        self.cumulated_reward += reward
        return reward

    def maze_distances(self):
        '''
        Shortest-path distances (number of moves) between all the cells of the board,
        as a dict: distances[a][b]. Computed once (breadth-first search from each cell).
        '''
        if self._maze_distances is None:
            distances = {}
            for start in self.valid_pos:
                d = {start: 0}
                frontier = [start]
                while frontier:
                    new_frontier = []
                    for (i, j) in frontier:
                        for (_, (di, dj)) in self.actions.values():
                            n = (i + di, j + dj)
                            if n in self.map.rooms and n not in d:
                                d[n] = d[(i, j)] + 1
                                new_frontier.append(n)
                    frontier = new_frontier
                distances[start] = d
            self._maze_distances = distances
        return self._maze_distances

    def _respawn_ghosts(self):
        '''
        Eaten ghosts come back ghost_respawn_delay moves after being eaten, and not before
        Pacman's power has ended (so a ghost that comes back is dangerous). A ghost comes back
        at a random cell at least ghost_respawn_min_distance moves away from Pacman.
        '''
        if self.power_credit > 0:
            return
        for ghost in list(self.dead_ghosts):
            if self.n_steps - ghost.eaten_at < self.ghost_respawn_delay:
                continue
            distances = self.maze_distances()[self.current_pacman_pos]
            occupied = {tuple(g.pos) for g in self.ghosts}
            cells = sorted(c for c, d in distances.items()
                           if d >= self.ghost_respawn_min_distance and c not in occupied)
            if not cells: # (very small board)
                cells = sorted(c for c in distances if c != self.current_pacman_pos and c not in occupied)
            ghost.pos = cells[np.random.randint(len(cells))]
            ghost.heading = None
            ghost.age = self.n_steps - 1 # incremented below like the other ghosts
            self.dead_ghosts.remove(ghost)
            self.ghosts.append(ghost)
            self.ghosts.sort(key=lambda g: g.id)

    def house_cell(self, ghost_id):
        '''Cell of the ghost house where the ghost 'ghost_id' waits.'''
        return self.map.house[ghost_id % len(self.map.house)]

    @property
    def n_ghosts_in_game(self):
        '''Ghosts on the board or waiting in the ghost house (eaten ghosts that never come back
        or have not yet come back at a random cell are not counted).'''
        return len(self.ghosts) + len(self.house_ghosts)

    def _release_ghosts(self):
        '''
        When Pacman has no power, each ghost in the ghost house leaves it with probability
        ghost_house_exit_prob, through the door, if no ghost is on it (so at most one ghost
        leaves at each move). If Pacman is on the door, the ghost catches him (unless
        pacman_blocks_door: then no ghost can leave). The exit time is memoryless: how long a ghost has already waited
        tells nothing about when it will leave, so the board shows all there is to know.
        '''
        if self.power_credit > 0:
            return 0
        door = self.map.house_door
        for ghost in list(self.house_ghosts):
            if np.random.random() >= self.ghost_house_exit_prob:
                continue
            if any(tuple(g.pos) == door for g in self.ghosts):
                continue
            if self.pacman_blocks_door and door == tuple(self.current_pacman_pos):
                continue
            ghost.pos = door
            ghost.heading = None
            ghost.age = self.n_steps - 1 # incremented below like the other ghosts
            self.house_ghosts.remove(ghost)
            self.ghosts.append(ghost)
            self.ghosts.sort(key=lambda g: g.id)
            if door == tuple(self.current_pacman_pos):
                return self._check_collision(ghost)
        return 0

    def clone(self):
        '''
        Fast copy of the environment for simulations (e.g. look-ahead search):
        only what changes during a game is copied, the map and the
        configuration are shared with the original.
        '''
        env = copy.copy(self)
        env.cookies = list(self.cookies)
        env.power_cookies = list(self.power_cookies)
        env.visited_pos = set(self.visited_pos)
        env.ghosts = [copy.copy(ghost) for ghost in self.ghosts]
        env.dead_ghosts = [copy.copy(ghost) for ghost in self.dead_ghosts]
        env.house_ghosts = [copy.copy(ghost) for ghost in self.house_ghosts]
        return env

    def get_all_actions(self):
        '''
        Returns the list of possible actions.
        ['E', 'N', 'W', 'S', 'I']
        '''
        return list(self.actions.keys())

    @property
    def n_actions(self):
        '''
        Returns the number of possible actions.
        '''
        return len(self.get_all_actions())
        
    @property
    def state(self):
        return (self.map_actions, # Map of the ground with actions possible in each position
                self.current_pacman_pos, # Pacman current position on the map
                self.pacman_heading, # Pacman current heading
                [ghost.pos for ghost in self.ghosts], # All ghosts positions on the map
                self.cookies, # Positions of normal cookies
                self.power_cookies, # Positions of power cookies
                self.power_credit, # Pacman's current power credit
                self.visited_pos) # Already eaten cookies (visited positions)

    @property
    def rgb_image_shape(self):
        rows = self.map_actions.shape[0]
        columns = self.map_actions.shape[1]
        # Borders are removed from the image (see function rgb_image() below).
        rows -= 2
        columns -= 2
        return (rows, columns, self.image_channels)
        
    @property
    def rgb_image(self):
        """
        Return the Pacman environment state as a RGB image 
        that can be used as input of a CNN.
        """
        #n_actions = self.map_actions.shape[2]
        
        ghosts_pos = [ghost.pos for ghost in self.ghosts + self.house_ghosts]# All ghosts positions on the map
        
        # RGB image
        rows = self.map_actions.shape[0]
        columns = self.map_actions.shape[1]
        rgb = np.zeros((rows, columns, self.image_channels), dtype=np.float32)
        
        # current percentage of power
        p = float(self.power_credit) / self.max_power_credit

        # Paint from lowest to highest priority (later layers overwrite earlier ones):
        # visited cells < power cookies < cookies < ghosts < pacman.
        # (Vectorised version of a per-cell loop: same image, much faster.)
        def paint(positions, color):
            if positions:
                ii, jj = zip(*positions)
                rgb[list(ii), list(jj)] = color
        paint(self.visited_pos, [1., 1., 1., 0.])      # White cells
        paint(self.power_cookies, [0., 1., 1., 0.])    # Blueish cookie
        paint(self.cookies, [0., 1., 0., 0.])          # Green cookie
        paint(ghosts_pos, [(1. - p)**2, 0., 0., p])    # Ghosts (red fades with power)
        paint([self.current_pacman_pos], [0., 0., 1., 0.]) # Blue pacman 

        # First and last rows are removed since they are the upper and lowerborders
        rgb_del = np.delete(rgb, [0, -1], axis=0)
        # First and last columns are removed since they are the left and right borders
        rgb_del = np.delete(rgb_del, [0, -1], axis=1)

        return rgb_del
        
    @property
    def feature_image_shape(self):
        rows, columns, _ = self.rgb_image_shape
        return (rows, columns, 5 + self.n_ghosts)

    @property
    def feature_image(self):
        """
        Richer alternative to rgb_image, with one binary plane per kind of object:
            0: walls (the ghost house included)
            1: cookies
            2: power cookies
            3: Pacman
            4 ... 4+n_ghosts-1: one plane per ghost (ghosts have different aggressiveness);
                                a ghost waiting in the ghost house is shown there
            last: Pacman's remaining power (power_credit / max_power_credit, constant plane)
        Unlike rgb_image, walls cannot be confused with empty cells and each
        ghost can be identified. Borders are removed as in rgb_image.
        """
        # The walls do not change: their plane is drawn once per board (_feature_base)
        base, index = self._feature_base()
        img = base.copy()
        flat = img.reshape(-1)

        def paint(positions, channel):
            if positions:
                cells = np.fromiter((index[c] for c in positions), dtype=np.intp, count=len(positions))
                flat[cells + channel] = 1.

        paint(self.cookies, 1)
        paint(self.power_cookies, 2)
        img[self.current_pacman_pos[0], self.current_pacman_pos[1], 3] = 1.
        for ghost in self.ghosts + self.house_ghosts: # (ghosts in the house are visible there)
            img[ghost.pos[0], ghost.pos[1], 4 + ghost.id] = 1.
        img[:, :, -1] = float(self.power_credit) / self.max_power_credit

        return img[1:-1, 1:-1]

    def _feature_base(self):
        '''
        The planes of feature_image with only the walls drawn, and the index of each cell's first
        plane in the flattened image (cell -> index), computed once per board.
        '''
        key = (board_key(self.map), self.n_ghosts)
        out = _FEATURE_BASES.get(key)
        if out is None:
            rows, columns = self.map_actions.shape[0], self.map_actions.shape[1]
            n_planes = 5 + self.n_ghosts
            base = np.zeros((rows, columns, n_planes), dtype=np.float32)
            if self.map.walls:
                ii, jj = zip(*self.map.walls)
                base[list(ii), list(jj), 0] = 1.
            index = {(i, j): (i * columns + j) * n_planes for i in range(rows) for j in range(columns)}
            out = (base, index)
            _FEATURE_BASES[key] = out
        return out

    def colormap(self, width, height, fig, ax, speed=0.12):
        '''
        Draw the last move: an animation of 3 images. 'speed' is the duration (in seconds) of the
        pause after each image. Only what moves is drawn again (see pacman_display.BoardView).
        '''
        
        # Get all ghosts positions and headings
        ghosts_pos = list()
        ghosts_heading = list()
        if self.ghosts + self.house_ghosts != []:
            # (ghosts waiting in the ghost house are drawn there, never as edible)
            ghosts = np.array([(ghost.pos, ghost.heading, ghost.color, ghost in self.house_ghosts)
                               for ghost in self.ghosts + self.house_ghosts], dtype=object)
            ghosts_pos = list(ghosts[:,0])
            ghosts_heading = list(ghosts[:,1])
            ghosts_color = list(ghosts[:,2])
            ghosts_in_house = list(ghosts[:,3])
        
        # Special for ghost that just died (eaten by Pacman)
        eaten_ghosts_pos = []
        for dead_ghost in self.dead_ghosts:
            if dead_ghost.age == self.n_steps:
                # if dead_ghost.pos != self.current_pacman_pos:
                #     print(f"Ghost {dead_ghost.id} current pos: {dead_ghost.pos}\nCurrent Pacman pos: {self.current_pacman_pos}")
                #     assert dead_ghost.pos == self.current_pacman_pos
                eaten_ghosts_pos.append(dead_ghost.pos)
        for ghost in self.house_ghosts:
            if getattr(ghost, "eaten_at", None) == self.n_steps:
                eaten_ghosts_pos.append(ghost.eaten_pos) # just eaten, sent back to the house
                
                
        cells = {"wall": (0,"black")} # Walls
        cells["valid"] = (1,"silver") # Rooms (i.e not wall cells)
        if self.map.house:
            cells["house"] = (2, "#9b7bc4") # Ghost house

        pacman_normal_color = '#0000FF'
        pacman_normal_ec = None
        pacman_color = pacman_normal_color
        pacman_alpha = 1.
        pacman_ec = pacman_normal_ec
        power_ratio = 0.
        power_cookie_color = '#00FF00'
        cookie_color = "yellow"
        edible_ghost_color = "gold"
        just_ate_power_cookie = (self.last_eaten_cookie['steps'] == self.n_steps
                                 and self.last_eaten_cookie['power'] == True)
        
        rows = self.map.rows
        columns = self.map.columns
        cookie_cells, power_cookie_cells = set(self.cookies), set(self.power_cookies)

        power_cookies = []
        cookies = []
        ghosts = []
        eaten_ghosts = []
        Z = np.zeros([rows, columns]) # Start with all black (== walls)
        for i in range(rows):
            for j in range(columns):
                if (i,j) in self.valid_pos:
                    Z[i, j] = cells["valid"][0]
                elif self.map[i, j] == 2:
                    Z[i, j] = cells["house"][0]
                else:
                    Z[i, j] = cells["wall"][0]
                if (i,j) in cookie_cells:
                    cookies.append((j + 0.5, rows - i - 0.5, 0.17, cookie_color))
                if (i,j) in power_cookie_cells:
                    power_cookies.append((j + 0.5, rows - i - 0.5, 0.22, power_cookie_color))
                if (ghosts_pos != [] and 
                    (i,j) in ghosts_pos):
                    ghosts_idx = [k for k, pos in enumerate(ghosts_pos) if pos == (i,j)]
                    x = j + 0.42
                    y = rows - i - 0.62
                    if len(ghosts_idx) > 1:
                        for idx in ghosts_idx:
                            color = ghosts_color[idx]
                            heading = ghosts_heading[idx]
                            # shift a bit
                            xs = x + (self._display_rng.random() - 0.5) * 0.3
                            ys = y + (self._display_rng.random() - 0.5) * 0.3
                            ghosts.append((xs, ys, color, heading, ghosts_in_house[idx]))
                    else:
                        idx = ghosts_idx[0]
                        color = ghosts_color[idx]
                        heading = ghosts_heading[idx]
                        ghosts.append((x, y, color, heading, ghosts_in_house[idx]))
                if (eaten_ghosts_pos != [] and 
                    (i,j) in eaten_ghosts_pos):
                    x = j + 0.42
                    y = rows - i - 0.62
                    eaten_ghosts = [(x,y) for pos in eaten_ghosts_pos if pos == (i,j)]
                if (i,j) == self.current_pacman_pos:
                    pacman_x = j + 0.54
                    pacman_y = rows - i - 0.52


        pacman_heading = self.pacman_heading
        if pacman_heading == None:
            pacman_heading = 'N'
            
        # Pacman with open mouth in direction of its heading
        pacmans_open = {'E': ((0.3,), {'theta1':40, 'theta2':320}),
                        'W': ((0.3,), {'theta1':220, 'theta2':140}),
                        'S': ((0.3,), {'theta1':-50, 'theta2':230}),
                        'N': ((0.3,), {'theta1':130, 'theta2':50})}

        match pacman_heading:
            case 'E':
                pacman_open = pacmans_open['E']
            case 'S':
                pacman_open = pacmans_open['S']
            case 'W':
                pacman_open = pacmans_open['W']
            case 'N':
                pacman_open = pacmans_open['N']

        view = BoardView.of(fig, ax)
        view.start_move(Z, [c for (_,c) in cells.values()], cookies, power_cookies)
        n_frames = 3
        for f in range(n_frames):
            view.clear()

            if self.power_credit != 0:
                pacman_color = power_cookie_color
                pacman_ec = "black"
                power_ratio = float(self.power_credit) / self.max_power_credit
                if power_ratio == 1 and f < 2:
                    pacman_color = pacman_normal_color
                    pacman_ec = None
                    
            elif self.dead and f > 0:
                pacman_color = "red"
                pacman_alpha = 0.4

            # Add the cookie that Pacman just ate
            if self.n_steps > 0 and self.last_eaten_cookie['steps'] == self.n_steps:
                alpha = 1.
                if f == 2:
                    alpha = 0.6
                i, j = self.last_eaten_cookie['pos']
                x = j + 0.5
                y = rows - i - 0.5
                if self.last_eaten_cookie['power'] == True:
                    power_cookie = mpatches.Circle((x,y), 0.22, color=power_cookie_color,
                                                   ec="none", alpha=alpha)
                    view.add(power_cookie)
                else:
                    cookie = mpatches.Circle((x,y), 0.17, color=cookie_color,
                                             ec="none", alpha=alpha)
                    view.add(cookie)
                    
                
            # Add Pacman
            pacmans = []
            if f == 0:
                pacman_shift_x = 0.
                pacman_shift_y = 0.
                if self.pacman_heading != None:
                    pacman_shift_i = self.actions[self.pacman_heading][1][0]
                    pacman_shift_j = self.actions[self.pacman_heading][1][1]
                    pacman_shift_x = (pacman_shift_j) * 0.6
                    pacman_shift_y = (pacman_shift_i) * 0.6
                x = pacman_x - pacman_shift_x
                y = pacman_y + pacman_shift_y
                if power_ratio != 0:
                    pacman_alpha = power_ratio
                    normal_pacman = mpatches.Wedge((x, y), *pacman_open[0], **pacman_open[1],
                                                   color=pacman_normal_color,
                                                   ec=pacman_normal_ec,
                                                   alpha=(1.-power_ratio))
                    pacmans.append(normal_pacman)
                pacman = mpatches.Wedge((x, y), *pacman_open[0], **pacman_open[1],
                                        color=pacman_color, ec=pacman_ec, alpha=pacman_alpha)
                pacmans.append(pacman)
                
            elif f == 1:
                pacman_shift_x = 0.
                pacman_shift_y = 0.
                if self.pacman_heading != None:
                    pacman_shift_i = self.actions[self.pacman_heading][1][0]
                    pacman_shift_j = self.actions[self.pacman_heading][1][1]
                    pacman_shift_x = (pacman_shift_j) * 0.3
                    pacman_shift_y = (pacman_shift_i) * 0.3
                x = pacman_x - pacman_shift_x
                y = pacman_y + pacman_shift_y
                # Pacman with close mouth
                if power_ratio != 0:
                    pacman_alpha = power_ratio
                    normal_pacman = mpatches.Circle((x, y), 0.3,
                                                    color=pacman_normal_color,
                                                    ec=pacman_normal_ec,
                                                    alpha=(1.-power_ratio))
                    pacmans.append(normal_pacman)
                pacman = mpatches.Circle((x, y), 0.3,
                                         color=pacman_color, ec=pacman_ec, alpha=pacman_alpha)
                pacmans.append(pacman)
            else: # f == 2
                if power_ratio != 0:
                    pacman_alpha = power_ratio
                    normal_pacman = mpatches.Wedge((pacman_x, pacman_y), *pacman_open[0], **pacman_open[1],
                                                     color=pacman_normal_color, ec=pacman_normal_ec,
                                                     alpha=(1.-power_ratio))
                    pacmans.append(normal_pacman)
                pacman = mpatches.Wedge((pacman_x, pacman_y), *pacman_open[0], **pacman_open[1],
                                        color=pacman_color, ec=pacman_ec, alpha= pacman_alpha)
                pacmans.append(pacman)

            if self.dead == False or f < 2:
                for pacman in pacmans:
                    view.add(pacman)

            # Add the just eaten ghosts (if any)
            if eaten_ghosts != [] :
                # Just display 1 ghost even is there is more than 1
                x, y = eaten_ghosts[0]
                color = edible_ghost_color
                if f < 2:
                    w = mpatches.FancyBboxPatch((x-0.01, y+0.01), 0.2, -0.12, ec="none", color='white',
                                                boxstyle=mpatches.BoxStyle("Roundtooth", pad=0.12))
                    ghost = mpatches.FancyBboxPatch((x,y), 0.2, 0.2, ec="black", color=color,
                                                    boxstyle=mpatches.BoxStyle("Roundtooth", pad=0.3))
                    ghost_eye_left = mpatches.Circle((x-0.05,y+0.15), 0.07, ec="none", color="white")
                    ghost_eye_right = mpatches.Circle((x+0.2,y+0.15), 0.07, ec="none", color="white")
                    view.add(ghost)
                    view.add(ghost_eye_left)
                    view.add(ghost_eye_right)
                    view.add(w)
                else:
                    ghost = mpatches.FancyBboxPatch((x,y), 0.2, 0.2, ec="black", color=color, alpha=0.6,
                                                    boxstyle=mpatches.BoxStyle("Roundtooth", pad=0.3))
                    view.add(ghost)
            
                 
            # Add the ghosts
            for (x,y, color, heading, in_house) in ghosts:
                    
                # Ghosts eyes color to be randomly selected from the list
                ghost_eye_color = ["white","white","white","white","white"]

                shift_x = 0
                shift_y = 0

                if f == 0:
                    ghost_eye_color = ["white","white","black","black","black"]
                    if heading != None:
                        shift_i = self.actions[heading][1][0]
                        shift_j = self.actions[heading][1][1]
                        shift_x = (shift_j) * 0.7
                        shift_y = (shift_i) * 0.7
                elif f == 1:
                    ghost_eye_color = ["white","white","black","black","black"]
                    if heading != None:
                        shift_i = self.actions[heading][1][0]
                        shift_j = self.actions[heading][1][1]
                        shift_x = (shift_j) * 0.3
                        shift_y = (shift_i) * 0.3

                x -= shift_x
                y += shift_y
                
                w = None

                if self.power_credit != 0 and not in_house:
                    if just_ate_power_cookie == False or f == 2:
                        color = edible_ghost_color
                        w = mpatches.FancyBboxPatch((x-0.01, y+0.01), 0.2, -0.12, ec="none", color='white',
                                                    boxstyle=mpatches.BoxStyle("Roundtooth", pad=0.12))
                    
                ghost = mpatches.FancyBboxPatch((x,y), 0.2, 0.2, ec="black", color=color,
                                                boxstyle=mpatches.BoxStyle("Roundtooth", pad=0.3))
                eyes_color = self._display_rng.choice(ghost_eye_color)
                ghost_eye_left = mpatches.Circle((x-0.05,y+0.15), 0.07, ec="none", color=eyes_color)
                ghost_eye_right = mpatches.Circle((x+0.2,y+0.15), 0.07, ec="none", color=eyes_color)
                
                view.add(ghost)
                view.add(ghost_eye_left)
                view.add(ghost_eye_right)
                if w != None:
                    view.add(w)

            if f == 2:
                self.points = self.cumulated_reward
                if self.end == True:
                    game_over = " GAME OVER"
                    if self.dead == True:
                        game_over += "\nPacman lost!"
                        fontcolor = 'red'
                    else:
                        game_over += "\nPacman won!"
                        fontcolor = 'lime'
                    view.add(ax.text(0.2, 0.6, game_over, transform=ax.transAxes,
                                     fontsize=22, color=fontcolor, fontweight='bold',
                                     verticalalignment='top'))
                
            info = f"Points: {self.points:.2f}"
            view.add(ax.text(0., 1.08, info, transform=ax.transAxes, fontsize=14,
                             verticalalignment='top'))
            view.show(speed)
