import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from .clustering import calculate_MAC_matrix
from matplotlib.colors import ListedColormap, BoundaryNorm

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from scipy.stats import qmc
from matplotlib.colors import ListedColormap, BoundaryNorm


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from scipy.stats import qmc
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.spatial import cKDTree



# ----------------------------------------------------------------------------- helpers

def _setup(model, mode, germ_bounds, delta):
    """ Set up the necessary components for plotting functions.

        Parameters
        ----------
        model : Mosaic
            The trained Mosaic model.
        mode : int
            Mode index for which to set up the plotting.
        germ_bounds : ndarray or None
            Bounds in the germ space. If None, they will be computed from the physical bounds.
        delta : float
            Small perturbation used to compute the physical bounds if `germ_bounds` is None.

        Returns
        -------
        Q : object
            The Q object from the model.
        classes : ndarray
            Array of class labels.
        germ_bounds : ndarray
            Array of germ space bounds.
        predict_idx : function
            Function to predict class indices for given samples.
    """
    Q = model.Q
    clf = model.mode_models[mode - 1].classifier
    if germ_bounds is None:
        phys = np.array([d.get_bounds(delta) for d in Q.variables.values()], dtype=float)
        germ_bounds = Q.variable2germ(phys.T).T
    classes = np.asarray(clf.get_classes())
    to_idx = {c: i for i, c in enumerate(classes)}

    def predict_idx(xi):
        """ Predict class indices for the given samples.

            Parameters
            ----------
            xi : ndarray
                Input samples for which to predict class indices.

            Returns
            -------
            idx : ndarray of shape (n_samples,)
                Predicted class indices for each sample.
        """
        if len(classes) == 1:                       # SubdomainClassifier returns zeros
            return np.zeros(len(xi), dtype=int)
        lab = np.asarray(clf.predict(xi)).astype(int)
        return np.vectorize(to_idx.get)(lab)

    return Q, classes, np.asarray(germ_bounds, dtype=float), predict_idx


def _panel_points(xi_fixed, dims, axes_1d):
    """ Grid points (germ space) varying `dims`, all other variables at `xi_fixed`.
        
        Parameters
        ----------
        xi_fixed : ndarray
            Fixed values for all variables not in `dims`.
        dims : list of int
            Indices of the dimensions to vary.
        axes_1d : list of ndarrays
            1D arrays representing the grid points for each dimension.

        Returns
        -------
        pts : ndarray
            Array of grid points with shape (n_points, n_parameters).
        shape : tuple
            Shape of the grid for the varying dimensions.
        """
    grids = np.meshgrid(*[axes_1d[d] for d in dims[::-1]])[::-1]   # first dim -> columns
    pts = np.tile(xi_fixed, (grids[0].size, 1))
    for d, g in zip(dims, grids):
        pts[:, d] = g.ravel()
    return pts, grids[0].shape


# ----------------------------------------------------------------------------- slice search

def _visibility(idx, n_cls, min_frac):
    """ Compute visibility of classes in slices.

        Parameters
        ----------
        idx : ndarray of shape (n_slices, n_points)
            Class indices for each point in each slice.
        n_cls : int
            Number of classes.
        min_frac : float
            Minimum fraction of points required for a class to be considered visible.

        Returns
        -------
        counts : ndarray of shape (n_slices,)
            Number of visible classes in each slice.
        frac : ndarray of shape (n_slices, n_cls)
            Fraction of points belonging to each class in each slice.
    """
    frac = np.stack([(idx == k).mean(axis=1) for k in range(n_cls)], axis=1)
    return (frac >= min_frac).sum(axis=1), frac


def _score(counts, frac, hc, min_frac):
    """ Compute a score for candidate slices based on visibility and distance.

        Parameters
        ----------
        counts : ndarray of shape (n_slices,)
            Number of visible classes in each slice.
        frac : ndarray of shape (n_slices, n_cls)
            Fraction of points belonging to each class in each slice.
        hc : ndarray of shape (n_slices, n_hidden)
            Hidden variable coordinates of the slices.
        min_frac : float
            Minimum fraction of points required for a class to be considered visible.

        Returns
        -------
        score : ndarray of shape (n_slices,)
            Computed score for each slice.
    """
    vis_min = np.where(frac >= min_frac, frac, np.inf).min(axis=1)
    vis_min[~np.isfinite(vis_min)] = 0
    dist = np.linalg.norm(hc, axis=1)
    return counts * 1e6 + np.minimum(vis_min, 0.05) * 1e4 - dist * 1e-2


def find_slices(model, mode, train_params=None, n_global=20000, n_cand=5000, k_neighbors=100,
                n_verify=64, n_design=32, refine_steps=30, n_grid=30, min_frac=0.003, germ_bounds=None, delta=1e-3,
                seed=0, verbose=False):
    """ For every panel of the pairplot, find hidden-variable values at which as many
        classes as possible are visible.

        Idea: class k is visible in the panel at hidden values h exactly when h lies in the
        projection of region k onto the hidden variables. So the best slice is where the
        most projections overlap.
        1. Classify one dense Halton sample of the whole space (plus training points),
            once for all panels.
        2. Per panel, estimate the panel composition at n_cand candidate hidden values
            from the labels of their k_neighbors nearest samples in the hidden variables
            (KD-tree, no classifier calls).
        3. Verify the best n_verify candidates (plus a small space-filling design) exactly
            on a coarse grid, then refine the
            winner with a short local search if it falls short of the estimate.

        Ties are broken by the smallest visible area (larger is easier to see) and then by
        closeness to the median.

        Parameters
        ----------
        model : object
            The model used for predictions.
        mode : str
            Mode of operation for the model.
        train_params : array-like, optional
            Training parameters to include in the Halton sample.
        n_global : int, optional
            Number of global Halton samples.
        n_cand : int, optional
            Number of candidate hidden values to consider.
        k_neighbors : int, optional
            Number of nearest neighbors to use for estimating panel composition.
        n_verify : int, optional
            Number of candidates to verify on the coarse grid.
        n_design : int, optional
            Number of points in the space-filling design.
        refine_steps : int, optional
            Number of steps for local refinement.
        n_grid : int, optional
            Number of points in the coarse grid.
        min_frac : float, optional
            Minimum fraction of points required for a class to be considered visible.
        germ_bounds : array-like, optional
            Bounds for the germ space.
        delta : float, optional
            Small perturbation for numerical stability.
        seed : int, optional
            Random seed for reproducibility.
        verbose : bool, optional
            If True, print progress information.

        Returns
        -------
            slices : dict {(i, j): xi_fixed (germ space)}, i <= j
            counts : dict {(i, j): number of visible classes}
    """

    Q, classes, gb, predict_idx = _setup(model, mode, germ_bounds, delta)
    m, n_cls = Q.num_variables(), len(classes)
    rng = np.random.default_rng(seed)
    lo, hi = gb[:, 0], gb[:, 1]
    width = hi - lo
    coarse = [np.linspace(*gb[k], n_grid) for k in range(m)]

    pts = qmc.scale(qmc.Halton(d=m, scramble=True, seed=seed).random(n_global), lo, hi)
    if train_params is not None:
        xt = Q.variable2germ(np.asarray(train_params, dtype=float))
        pts = np.vstack([pts, np.clip(xt, lo, hi)])
    lab = predict_idx(pts)
    u = (pts - lo) / width                                         # scaled to [0, 1]
    design = qmc.scale(qmc.Halton(d=m, scramble=True, seed=seed + 1).random(n_design), lo, hi)

    def evaluate(hc, hidden, dims):
        """ Evaluate the visibility score for a set of hidden configurations.

            Parameters
            ----------
            hc : ndarray of shape (n_candidates, n_hidden)
                Hidden configurations to evaluate.
            hidden : list of int
                Indices of the hidden variables.
            dims : list of int
                Indices of the plotted variables.

            Returns
            -------
            cnt : ndarray of shape (n_candidates, n_classes)
                Count of visible classes for each candidate.
            frac : ndarray of shape (n_candidates, n_classes)
                Fraction of visible classes for each candidate.
            score : ndarray of shape (n_candidates,)
                Visibility score for each candidate.
        """
        batch = np.vstack([_panel_points(_with(hidden, h, m), dims, coarse)[0] for h in hc])
        idx = predict_idx(batch).reshape(len(hc), -1)
        cnt, frac = _visibility(idx, n_cls, min_frac)
        return cnt, frac, _score(cnt, frac, hc, min_frac)

    slices, counts_out = {}, {}
    panels = [(i, i) for i in range(m)] + list(combinations(range(m), 2))
    for key in panels:
        dims = sorted(set(key))
        hidden = [k for k in range(m) if k not in dims]
        if not hidden:
            slices[key], counts_out[key] = np.zeros(m), None
            continue

        # --- 1) estimate the panel composition around every sample point ------------
        # The k nearest samples in the hidden variables are spread over the plotted
        # variables, so their labels approximate what the panel at that h would show.
        H = u[:, hidden]
        median_u = ((0 - lo) / width)[hidden]
        cand_u = np.vstack([median_u, H[rng.permutation(len(H))[:n_cand]]])
        _, nn = cKDTree(H).query(cand_u, k=k_neighbors)
        nn_lab = lab[nn]
        est_frac = np.stack([(nn_lab == k).mean(axis=1) for k in range(n_cls)], axis=1)
        cand = cand_u * width[hidden] + lo[hidden]                 # back to germ space
        est_cnt = (est_frac > 0).sum(axis=1)
        est_sc = _score(est_cnt, est_frac, cand, 1e-9)

        # --- 2) verify the most promising candidates exactly ------------------------
        order = np.argsort(-est_sc)
        chosen, seen_cells = [0], set()                            # always verify median
        for i in order:                                            # skip near-duplicates
            cell = tuple(np.floor(cand_u[i] / 0.02).astype(int))
            if cell not in seen_cells:
                seen_cells.add(cell)
                chosen.append(i)
            if len(chosen) >= n_verify:
                break
        hc = np.vstack([cand[chosen], design[:, hidden]])
        cnt, frac, sc = evaluate(hc, hidden, dims)

        # --- 3) short local search if the estimate promised more ----------------------
        target = max(est_cnt.max(), cnt.max())
        cur, cur_s, step = hc[np.argmax(sc)], sc.max(), 0.1
        for _ in range(refine_steps if cnt.max() < target else 0):
            prop = np.clip(cur + rng.normal(0, step, (8, len(hidden))) * width[hidden],
                           lo[hidden], hi[hidden])
            c2, f2, s2 = evaluate(prop, hidden, dims)
            hc, cnt, sc = np.vstack([hc, prop]), np.r_[cnt, c2], np.r_[sc, s2]
            b = int(np.argmax(s2))
            if s2[b] > cur_s:
                cur, cur_s = prop[b], s2[b]
            else:
                step *= 0.7
            if cnt.max() >= target or step < 0.005:
                break

        best = int(np.argmax(sc))
        slices[key], counts_out[key] = _with(hidden, hc[best], m), int(cnt[best])
        if verbose:
            print(f"panel {key}: {cnt[best]}/{n_cls} visible (estimated max {est_cnt.max()}), "
                  f"{len(hc)} slices verified")
    return slices, counts_out


def _with(hidden, values, m):
    """ Construct a full parameter vector from hidden values.

        Parameters
        ----------
        hidden : array_like
            Indices of the hidden variables.
        values : array_like
            Values for the hidden variables.
        m : int
            Total number of parameters.

        Returns
        -------
        xi : ndarray
            Full parameter vector with hidden values inserted.
    """
    xi = np.zeros(m)
    xi[hidden] = values
    return xi


# ----------------------------------------------------------------------------- plotting

def plot_classification_regions(model, mode, slices="auto", n_grid=200, fixed=None,
                                germ_bounds=None, delta=1e-3, train_params=None,
                                figsize=None, annotate=True, **search_kwargs):
    """ Pairplot of the subdomain classifier's regions for one mode, using 2D slices.

        Parameters
        ----------
        model : Mosaic
            A trained Mosaic model.
        mode : int
            1-based mode index.
        slices : {"auto", "median"} or dict
            "auto": per panel, search hidden-variable values that show as many classes as
            possible (see find_slices). "median": all hidden variables at their median, or
            at `fixed` if given. A dict as returned by find_slices is also accepted.
        fixed : array_like (n_params,), optional
            Physical values for hidden variables when slices="median".
        train_params : ndarray (n_samples, n_params), optional
            Training parameters in physical units to overlay.
        annotate : bool
            Write the hidden-variable values of each panel into the panel.
        **search_kwargs
            Passed to find_slices (n_candidates, n_grid, min_frac, seed).
    """
    Q, classes, gb, predict_idx = _setup(model, mode, germ_bounds, delta)
    names, m, n_cls = Q.variable_names(), Q.num_variables(), len(classes)

    if isinstance(slices, dict):
        panel_xi = slices
    elif slices == "auto":
        panel_xi, _ = find_slices(model, mode, train_params=train_params, germ_bounds=gb,
                                  delta=delta, **search_kwargs)
    elif slices == "median":
        base = np.zeros(m) if fixed is None else Q.variable2germ(
            np.asarray(fixed, dtype=float).reshape(1, -1))[0]
        panel_xi = {k: base for k in [(i, i) for i in range(m)] + list(combinations(range(m), 2))}
    else:
        raise ValueError("slices must be 'auto', 'median' or a dict")

    xi_axes = [np.linspace(*gb[k], n_grid) for k in range(m)]

    def phys_axis(k, xi_fixed):
        tmp = np.tile(xi_fixed, (n_grid, 1))
        tmp[:, k] = xi_axes[k]
        return Q.germ2variable(tmp)[:, k]

    palette = sns.color_palette("Paired", max(n_cls, 2))[:n_cls]
    cmap = ListedColormap(palette)
    norm = BoundaryNorm(np.arange(n_cls + 1) - 0.5, n_cls)

    seen = set()
    fig, axes = plt.subplots(m, m, figsize=figsize or (3 * m, 3 * m), squeeze=False, layout='constrained')
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04, hspace=0.04)
    for r in range(m):
        for c in range(m):
            ax = axes[r, c]
            key = (min(r, c), max(r, c))
            xi_fixed = np.asarray(panel_xi[key], dtype=float)
            px_1d = phys_axis(c, xi_fixed)
            if r == c:
                pts, _ = _panel_points(xi_fixed, [c], xi_axes)
                idx = predict_idx(pts)
                ax.pcolormesh(px_1d, [0, 1], idx[None, :-1], cmap=cmap, norm=norm, shading="flat")
                ax.set_yticks([])
            else:
                py_1d = phys_axis(r, xi_fixed)
                pts, shape = _panel_points(xi_fixed, [r, c], xi_axes)   # rows=r, cols=c
                idx = predict_idx(pts).reshape(shape)
                px, py = np.meshgrid(px_1d, py_1d)
                ax.pcolormesh(px, py, idx, cmap=cmap, norm=norm, shading="nearest", alpha=0.85)
                for k in np.unique(idx):
                    ax.contour(px, py, (idx == k).astype(float), levels=[0.5],
                               colors="k", linewidths=0.8)
                if train_params is not None:
                    tp = np.asarray(train_params)
                    ax.scatter(tp[:, c], tp[:, r], s=6, c="k", alpha=0.4)
                ax.set_ylim(py_1d[0], py_1d[-1])
            ax.set_xlim(px_1d[0], px_1d[-1])
            seen.update(np.unique(idx).tolist())

            hidden = [k for k in range(m) if k not in (r, c)]
            if annotate and hidden:
                # hidden-variable values above the panel (small title), not on top of the regions
                vals = Q.germ2variable(xi_fixed.reshape(1, -1))[0]
                items = [f"{names[k]}={vals[k]:.3g}" for k in hidden]
                txt = "\n".join(",  ".join(items[i:i + 2]) for i in range(0, len(items), 2))
                ax.set_title(txt, fontsize=7, color="0.3", pad=3)

            if r == m - 1:
                ax.set_xlabel(names[c])
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(names[r])
            if c != 0 or r == c:
                ax.set_yticklabels([])

    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[i]) for i in range(n_cls)]
    fig.legend(handles, [str(c) for c in classes], title="label", loc="outside right center", frameon=False)
    how = "searched slices" if not (isinstance(slices, str) and slices == "median") else "median slices"
    title = f"Classification regions in mode {mode} ({how})"
    missing = [str(classes[i]) for i in range(n_cls) if i not in seen]
    if missing:
        title += f"\nnot visible in any panel: {', '.join(missing)}"
    fig.suptitle(title)
    return fig, axes

def plot_space_division(model, mode, n_samples=10000):
    """ Return a seaborn PairGrid object showing the division of the variables space for a given mode.
    
        Parameters
        ----------
        model : Mosaic
            A Mosaic model object.
                        
        mode : int
            The mode for which the parametric space division is to be visualized.

        n_samples : int
            The number of variable samples to draw from the model for visualization.
            
        Returns
        -------
        g : seaborn PairGrid object
            A seaborn PairGrid object showing the division of the parametric space for the given mode"""

    if model.n_demo_samples is None or model.n_demo_samples != n_samples:
        model.demo_variables = model.sample(n_samples)
        model.demo_labels = model.get_class_labels(model.demo_variables)
        model.n_demo_samples = n_samples
    
    # labels = model.get_class_labels(model.demo_variables)
    n_clusters = len(np.unique(model.demo_labels[:, mode-1]))

    x_data = pd.DataFrame(model.demo_variables, columns=model.Q.variable_names())
    x_data.insert(min(3, x_data.shape[1]), "label", model.demo_labels[:, mode - 1].astype(int))

    palette=sns.color_palette("Paired", n_clusters)
    g = sns.PairGrid(x_data, hue="label", palette=palette)
    g.map_diag(sns.histplot)
    g.map_offdiag(sns.scatterplot, s=10, linewidth=0, alpha=0.8)
    g.add_legend(markerscale=1.8)
    g.fig.suptitle("Variable space division in mode {}".format(mode))
    g.fig.subplots_adjust(top=1 - 0.5 / g.fig.get_size_inches()[1])   # room for the title, any grid size

    return g

def plot_reference_eigenvectors(model, mode):
    """ Return a matplotlib figure showing the reference eigenvectors for a given mode.
    
        Parameters
        ----------
        model : Mosaic
            A Mosaic model object.
                        
        mode : int
            The mode for which the reference eigenvectors are to be visualized.
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            A matplotlib figure showing the reference eigenvectors for the given mode"""
    
    reference_eigenvectors = model.get_reference_vectors()[mode-1]

    n_clusters = len(reference_eigenvectors)

    palette=sns.color_palette("Paired", n_clusters)

    colors = iter(palette)


    fig, ax = plt.subplots(n_clusters, figsize=(7, 1.1 * n_clusters + 1.2), sharex=True, layout='constrained')
    if n_clusters == 1:
        fig.suptitle("Reference eigenvector of mode {}".format(mode))
    else:
        fig.suptitle("Reference eigenvectors of mode {}".format(mode))

    if n_clusters == 1:
        ax.plot(reference_eigenvectors[0, :], color=next(colors))
    else:
        for i in range(n_clusters):
            ax[i].plot(reference_eigenvectors[i, :], color=next(colors), label=i)
            if i != n_clusters-1:
                ax[i].set_xticklabels([])
                ax[i].set_xticks([])
        ax[i].set_xlabel("Nodes")
        # legend outside the panels, on the right
        fig.legend(title="Cluster", loc="outside right upper", frameon=False)
    return fig

def plot_reference_correlation_matrix(model, mode):
    """ Return a matplotlib figure showing the correlation matrix of the reference eigenvectors for a given mode.
    
        Parameters
        ----------
        model : Mosaic
            A Mosaic model object.
                        
        mode : int
            The mode for which the correlation matrix of the reference eigenvectors is to be visualized.
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            A matplotlib figure showing the correlation matrix of the reference eigenvectors for the given mode"""
    
    reference_eigenvectors = model.get_reference_vectors()[mode-1]

    n_clusters = len(reference_eigenvectors)

    
    mac_matrix = calculate_MAC_matrix(reference_eigenvectors, reference_eigenvectors)

    fig = plt.figure(figsize=(6.5, 6), layout='constrained')
    fig.suptitle("Correlations between the reference eigenvectors of mode {}".format(mode))
    im = plt.imshow(mac_matrix, interpolation='none', vmin=0, vmax=1, aspect='equal')

    ax = plt.gca()

    ax.set_xticks(np.arange(0, n_clusters, 1))
    ax.set_yticks(np.arange(0, n_clusters, 1))

    ax.set_xlabel("Reference eigenvectors")
    ax.set_ylabel("Reference eigenvectors")

    ax.set_xticklabels(np.arange(0, n_clusters, 1))
    ax.set_yticklabels(np.arange(0, n_clusters, 1))

    ax.set_xticks(np.arange(-.5, n_clusters, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n_clusters, 1), minor=True)

    ax.grid(which='minor', color='k', linestyle='-', linewidth=2)
    ax.tick_params(which='minor', bottom=False, left=False)

    for i in range(n_clusters):
        for j in range(n_clusters):
            # white text on the dark (low MAC) cells, black on the bright ones
            text = ax.text(j, i, f"{mac_matrix[i, j]:.2f}",
                        ha="center", va="center", color="k" if mac_matrix[i, j] > 0.5 else "w",
                        fontsize=max(6, min(10, 60 / n_clusters)))
    # colorbar next to the matrix, sized by the layout so it is never cut off
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("MAC value")
    
    return fig