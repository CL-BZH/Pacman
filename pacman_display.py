'''
The window where a game is drawn (used by PacmanEnvironment.colormap).

Only a few things move from one image to the next. BoardView draws the maze once and keeps the picture;
the cookies are drawn on it again only when one is eaten; for each image, the picture is put back and
Pacman, the ghosts and the points are drawn over it. Everything also stays in the matplotlib axes: when
the window needs a complete drawing (resized, covered...), matplotlib does it as usual.
'''
import warnings
import matplotlib
import numpy as np
from IPython.display import clear_output
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PatchCollection
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches


class BoardView:
    # Draw everything at each image, as matplotlib does by default (slower: pacman_play.py --redraw)
    redraw = False

    @staticmethod
    def of(fig, ax):
        '''The view of these axes (created at the first call, or if the axes were cleared).'''
        view = getattr(ax, "pacman_view", None)
        if view is None or (view.mesh is not None and view.mesh not in ax.collections):
            view = ax.pacman_view = BoardView(fig, ax)
        return view

    def __init__(self, fig, ax):
        self.fig, self.ax = fig, ax
        self.board = None               # what the maze's drawing was made from
        self.mesh = None
        self.cookies, self.cookies_drawn = None, None
        self.moving = []                # what is drawn over the maze and the cookies
        self.maze_picture = None        # the maze alone
        self.background = None          # the maze and the cookies
        self.shown = False
        self.own_drawing = False
        # In a notebook, each image is a new output; elsewhere the window is updated in place
        self.notebook = "inline" in matplotlib.get_backend().lower()
        if not self.notebook:
            fig.canvas.mpl_connect("draw_event", self._drawn_by_matplotlib)

    def _drawn_by_matplotlib(self, event):
        '''A complete drawing: the window may have changed, the pictures kept are not valid any more.'''
        if not self.own_drawing:
            self.maze_picture = self.background = None

    def start_move(self, Z, colors, cookies, power_cookies):
        '''
        The maze (Z: a number per cell, colors: the color of each number) and the cookies left: lists
        of (x, y, radius, color).
        '''
        board = (Z.shape, Z.tobytes(), tuple(colors))
        if board != self.board:
            self.ax.cla()
            self.moving, self.cookies, self.cookies_drawn = [], None, None
            self.mesh = self.ax.pcolormesh(Z[::-1], cmap=ListedColormap(colors), edgecolors='k', alpha=0.8)
            self.ax.set_axis_off()
            self.board = board
            self.maze_picture = self.background = None
        circles = (tuple(power_cookies), tuple(cookies))
        if circles != self.cookies_drawn:
            if self.cookies is not None:
                self.cookies.remove()
            self.cookies = PatchCollection([mpatches.Circle((x, y), r, color=c, ec="none")
                                            for group in circles for x, y, r, c in group], match_original=True)
            self.ax.add_collection(self.cookies, autolim=False)
            self.cookies_drawn = circles
            self.background = None

    def clear(self):
        '''Start a new image: remove what moves.'''
        for artist in self.moving:
            artist.remove()
        self.moving = []

    def add(self, artist):
        '''Something that moves, drawn over what was added before.'''
        if artist.axes is None:
            self.ax.add_artist(artist)
        self.moving.append(artist)

    def show(self, seconds):
        '''Show the image, then wait (the window stays alive meanwhile).'''
        canvas = self.fig.canvas
        if self.notebook or self.redraw or not isinstance(canvas, FigureCanvasAgg):
            if self.notebook:
                clear_output(wait=True)
            plt.pause(seconds)
            return
        if not self.shown:
            # From now on, no complete drawing each time something changes in the axes
            self.fig.stale_callback = None
            with warnings.catch_warnings():         # (without a screen, show() only warns)
                warnings.simplefilter("ignore")
                plt.show(block=False)
            canvas.flush_events()
            self.shown = True
        self._draw(canvas)
        canvas.blit(self.fig.bbox)
        if seconds > 0:
            canvas.start_event_loop(seconds)

    def _draw(self, canvas):
        '''Compose the image in the memory of the canvas.'''
        if self.maze_picture is None:
            over = [self.cookies] + self.moving
            for artist in over:
                artist.set_visible(False)
            self.own_drawing = True
            FigureCanvasAgg.draw(canvas)            # (in memory only, not on the screen)
            self.own_drawing = False
            for artist in over:
                artist.set_visible(True)
            self.maze_picture = canvas.copy_from_bbox(self.fig.bbox)
            self.background = None
        if self.background is None:
            canvas.restore_region(self.maze_picture)
            self.ax.draw_artist(self.cookies)
            self.background = canvas.copy_from_bbox(self.fig.bbox)
        else:
            canvas.restore_region(self.background)
        for artist in self.moving:
            self.ax.draw_artist(artist)
        self.fig.stale = False
