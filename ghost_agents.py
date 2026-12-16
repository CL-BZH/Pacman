#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Apr 27 20:53:00 2024

@author: chris
"""

from pacman_conf import Pos
from pacman_maps import PacmanMap, board_cache, board_key
import math
import numpy as np
from typing import List
from dataclasses import dataclass
import heapq

from enum import Enum

# Shortest paths of the chasing ghosts, by (maze, start, destination) (see PacmanGhost._find_path_to)
_PATH_CACHE = board_cache()

class EdibleGhostBehaviors(Enum):
    FLEE_SLOW = 1
    FLEE_FAST = 2
    FREEZE = 3
    RANDOM = 4
    KAMIKAZE = 5

class PacmanGhost:
    def __init__(self, pacman_map: PacmanMap, pos: Pos, aggressiveness = 0.85, color="red",
                 id=0, heading:str=None, edible_ghost_behavior:EdibleGhostBehaviors=EdibleGhostBehaviors.FLEE_SLOW):
        self.map = pacman_map
        self.aggressiveness = aggressiveness
        self.current_aggressiveness = self.aggressiveness # Level of aggressiveness (when 0 the ghost must run away from pacman)
        self.pos = pos # Current position
        self.heading = heading # Current heading if any
        self.color = color
        self.id = id
        self.age = 0 # At each step of the game the ghost age is increased by 1
        self.edible_ghost_behavior = edible_ghost_behavior

    # Define the Node class
    @dataclass
    class Node:
        parent_pos: Pos
        f: float # Total cost of the node (g + h)
        g: float # Cost from start to this node
        h: float # Heuristic cost from this node to destination
            
    def _find_path_to(self, env) -> List[Pos]:
        dest: Pos  = env.current_pacman_pos
        # Implement the A* search algorithm
        def a_star_search(dest):
            path=[]
            
            # Check if the destination is reachable
            if self.map.is_blocked(*dest):
                return path
            
            # Check if we are already at the destination
            if self.pos == dest:
                return path
            
            # Initialize the closed list (visited nodes)
            closed_list = [[False for _ in range(self.map.columns)] for _ in range(self.map.rows)]
            # Initialize each nodes
            nodes = [[self.Node(None, float('inf'),float('inf'), 0)
                             for _ in range(self.map.columns)] for _ in range(self.map.rows)]
            
            # Initialize the start node
            i = self.pos[0]
            j = self.pos[1]
            nodes[i][j].f = 0.
            nodes[i][j].g = 0.
            nodes[i][j].h = 0.
            nodes[i][j].parent_i = i
            nodes[i][j].parent_j = j
            
            # Initialize the open list (nodes to be visited) with the start node
            open_list = []
            heapq.heappush(open_list, (0.0, i, j))
            
            # Flag that tells whether destination is found
            found_dest = False
            
            while len(open_list) > 0:
                # Pop the node with the smallest f value from the open list
                _, i, j = heapq.heappop(open_list)
            
                # Mark the node (i,j) as visited
                closed_list[i][j] = True
            
                # For each direction, check the successors 
                for d_i, d_j in env.dir.values():
                    new_i = i + d_i
                    new_j = j + d_j
                    
                    # If the successor is unblocked, and not visited
                    if self.map.is_unblocked(new_i, new_j) and not closed_list[new_i][new_j]:
                        # Check if we reach the destination
                        if (new_i, new_j) == dest:
                            # Set the parent of the destination cell
                            nodes[new_i][new_j].parent_i = i
                            nodes[new_i][new_j].parent_j = j
                            found_dest = True
                            break
                        else:
                            # Calculate the new f, g, and h values
                            g_new = nodes[i][j].g + 1.0
                            h_new = np.linalg.norm(np.array((new_i, new_j)) - np.array(dest))
                            f_new = g_new + h_new
                            
                            # If the cell is not in the open list or the new f value is smaller
                            if nodes[new_i][new_j].f == float('inf') or f_new < nodes[new_i][new_j].f:
                                # Add the cell to the open list
                                heapq.heappush(open_list, (f_new, new_i, new_j))
                                # Update the cell info
                                nodes[new_i][new_j].f = f_new
                                nodes[new_i][new_j].g = g_new
                                nodes[new_i][new_j].h = h_new
                                nodes[new_i][new_j].parent_i = i
                                nodes[new_i][new_j].parent_j = j
                        
                # If the destination is reached
                if found_dest:
                    row = dest[0]
                    col = dest[1]
                    
                    # Trace the path from destination to source using parent cells
                    while not (nodes[row][col].parent_i == row and nodes[row][col].parent_j == col):
                        path.append((row, col))
                        row, col = nodes[row][col].parent_i, nodes[row][col].parent_j
                    
                    # Add the source cell to the path
                    path.append(self.pos)
                    # Reverse the path to get the path from source to destination
                    path.reverse()
                    break
                    
            return path
                
        # The shortest path depends only on the maze, the ghost's cell and Pacman's cell: it is
        # computed once for each (start, destination) pair (the searches, which simulate the
        # game many times, ask for the same paths again and again)
        key = (board_key(self.map), tuple(int(c) for c in self.pos), tuple(int(c) for c in dest))
        path = _PATH_CACHE.get(key)
        if path is None:
            path = a_star_search(dest)
            _PATH_CACHE[key] = path
        return path

    def move(self, env):
        '''
        Move the ghost one cell. The rules are those of the original implementation, with the
        same random draws in the same order (so that a game replays identically); the
        candidate cells of each cell and the directions of the moves are computed once per
        board (_cell_moves), and the distances with plain floats (the same IEEE operations as
        numpy's: sqrt of a sum of squares of integers, squares as products).
        '''
        ghost_pos = self.pos
        heading = self.heading
        all_moves, deltas, stays = _cell_moves(env, ghost_pos)
        keep = getattr(env, "ghost_keep_direction", False)

        def keeps_heading(k):
            '''
            True if the k-th move keeps the ghost's current direction.
            The original game (v1) compared the position with the direction
            letter, which is never true: its ghosts have no preference for
            their direction. The fix is enabled by the configuration
            (PacmanConf.ghost_keep_direction), so that game v1 is unchanged.
            '''
            if not keep:
                return False # original comparison (a position against a letter: never true)
            return heading is not None and env.headings[deltas[k]] == heading

        def dist_to_pacman(k):
            pi, pj = env.current_pacman_pos
            di, dj = float(pi - all_moves[k, 0]), float(pj - all_moves[k, 1])
            return math.sqrt(di * di + dj * dj)

        n = len(stays)
        # First, update the ghost aggressiveness level
        # (it will be 0 if pacman has power credit)
        aggressiveness = (env.power_credit == 0) *  self.aggressiveness
        if np.random.binomial(1, aggressiveness):
            # Attack pacman
            if self.id == 0 or self.id == 1:
                path = self._find_path_to(env)
                path_len = len(path)
                if path_len > 1:
                    new_pos = path[1]
                else:
                    new_pos = ghost_pos
            else:
                # Compute a probability weight for each possible move
                weights = [float(env.map.max_dist)] * n
                for k in range(n):
                    if stays[k]:
                        weights[k] = 0.
                        continue
                    if heading != None and keeps_heading(k):
                        # Encourage to keep same direction
                        weights[k] *= 1.5
                    # Go towards pacman
                    dist = dist_to_pacman(k)
                    dist += 0.0001 # Avoid divide by 0
                    weights[k] /= dist * dist # Square the distance to increase the differences
                weights = np.array(weights)
                p = weights / np.sum(weights)
                idx = np.argmax(np.random.multinomial(1, p))
                new_pos = all_moves[idx]
        else:
            weights = [1.] * n
            for k in range(n):
                if aggressiveness == 0:
                    # pacman has the power to eat the ghosts
                    if self.edible_ghost_behavior == EdibleGhostBehaviors.FREEZE:
                        # The ghost freeze to its current position
                        weights[k] = 1. if stays[k] else 0.
                    else:
                        dist = dist_to_pacman(k)
                        on_pacman = (int(all_moves[k, 0]), int(all_moves[k, 1])) == tuple(env.current_pacman_pos)
                        if self.edible_ghost_behavior == EdibleGhostBehaviors.FLEE_SLOW:
                            # Flee away from pacman
                            weights[k] *= math.sqrt(dist) # use sqrt to give a chance to pacman to catch the ghost
                        elif self.edible_ghost_behavior == EdibleGhostBehaviors.FLEE_FAST:
                            # Flee away from pacman
                            weights[k] *= dist
                            if on_pacman:
                                weights[k] = 0.
                        elif self.edible_ghost_behavior == EdibleGhostBehaviors.KAMIKAZE:
                            dist += 0.0001 # In case dist == 0
                            weights[k] *= 1. / (dist * dist)
                        else: # edible_ghost_behavior == RANDOM
                            # uniform distribution among the moves that do not
                            # send the ghost into pacman.
                            weights[k] = 0. if on_pacman else 1.
                elif keeps_heading(k):
                    # Encourage to keep same direction
                    weights[k] *= 1.5
            weights = np.array(weights)
            p = weights / np.sum(weights)
            idx = np.argmax(np.random.multinomial(1, p))
            new_pos = all_moves[idx]

        self.heading = env.heading(np.asarray(ghost_pos), new_pos)
        self.pos = tuple(new_pos)


# Candidate cells of the ghosts, by (board, cell): computed once (see PacmanGhost.move)
_MOVES_CACHE = board_cache()


def _cell_moves(env, pos):
    '''
    The cells a ghost at 'pos' can reach in one move (staying included), in the order of the
    original implementation (a set of the cells of env.map_actions, made into an array), with
    the displacement of each move and whether it is staying.
    '''
    key = (board_key(env.map), int(pos[0]), int(pos[1]))
    out = _MOVES_CACHE.get(key)
    if out is not None:
        return out
    moves = np.asarray(list(set(map(tuple, env.map_actions[pos[0], pos[1]]))))
    deltas = [(int(m[0]) - key[1], int(m[1]) - key[2]) for m in moves]
    stays = [d == (0, 0) for d in deltas]
    out = (moves, deltas, stays)
    _MOVES_CACHE[key] = out
    return out
