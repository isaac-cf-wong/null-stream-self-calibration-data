"""Produce the binary black hole figures of the paper from the archived run results.

Figures 1, 2 and 3 of the main text and Figures 5 and 6 of Appendices A and E:
average_standard_deviation_vs_network_snr_total.pdf,
average_standard_deviation_vs_number_of_signals_total.pdf,
corner_relative_calibration_ET{2,3}_ET1_32_Hz.pdf,
injection_calibration_error.pdf and calibration_envelope_ET{2,3}_ET1_3_signals.pdf.
"""

import argparse

import matplotlib
import matplotlib.pyplot as plt
import bilby
from bilby.core.result import Result
from bilby import read_in_result
from scipy.interpolate import interp1d
from bilby.gw.detector.calibration import CubicSpline
from bilby.gw.utils import spline_angle_xform
import numpy as np
from pathlib import Path
from tqdm import tqdm
from matplotlib.offsetbox import AnchoredText
import matplotlib.lines as mlines
import pandas as pd
import corner
import logging

REPO = Path(__file__).resolve().parents[1]

logger = logging.getLogger("PRODUCTION")
logger.propagate = False
logger.setLevel(logging.INFO)
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(
    logging.Formatter(
        "%(asctime)s %(name)s %(levelname)-8s: %(message)s", datefmt="%H:%M"
    )
)
stream_handler.setLevel(logging.INFO)
logger.addHandler(stream_handler)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--data-dir",
    type=Path,
    default=REPO / "data" / "null-stream-self-calibration-data-products",
    help="Directory of the extracted data products.",
)
parser.add_argument(
    "--output-dir", type=Path, default=REPO / "figures", help="Directory for the figures."
)
args = parser.parse_args()
DATA_DIR = args.data_dir
OUTPUT_DIR = args.output_dir
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

matplotlib.style.use(REPO / "paper.style")




seed = 12
np.random.seed(seed)
bilby.core.utils.random.seed(seed)


# ## Main Text

# ### FIG. 1 Change of ratio of geometric mean of standard deviations between posterior and prior distribution as a function of network SNR



logger.info("FIG. 1")




N = 15
run = np.arange(N)
run_directory = "PE_runs_BBH_injection_varying_SNR_8Hz"
result_dir = DATA_DIR / run_directory
filename = [f"{result_dir}/outdir_{r}/bbh_injection_result.json" for r in run]




# Add a method to the Result class


@property
def detectors(self) -> np.ndarray:
    """Get an array of detector labels.

    Returns:
        np.ndarray: An array of detector labels.
    """
    if not hasattr(self, "_detectors"):
        self._detectors = np.unique(
            [
                param.split("_")[1]
                for param in self.search_parameter_keys
                if "recalib_" in param
            ]
        )
    return self._detectors


def get_calibration_amplitude_error_priors(self, detector: str) -> np.ndarray:
    """Get the priors of the calibration amplitude error.

    Args:
        detector (str): Label of the detector.

    Raises:
        ValueError: priors are not found.
        ValueError: Input priors are not understood.

    Returns:
        np.ndarray: Prior of the calibration amplitude error.
    """
    priors = getattr(self, "priors", False)
    if isinstance(priors, dict):
        amp_priors_params = self.get_calibration_amplitude_parameters(detector=detector)
        return np.array([priors[param] for param in amp_priors_params])
    elif priors is False:
        raise ValueError(f"priors are not found.")
    else:
        raise ValueError(f"Input priors={priors} not understood")


def compute_standard_deviation_ratio(
    self, parameters: str | None = "total"
) -> np.ndarray:
    """Computes the ratio of the geometric mean of the generalized standard deviation between the posterior and the prior.
    The generalized standard deviation is defined as the square root of the determinant of the covariance matrix.
    The geometric mean is defined as the d-th root of the generalized standard deviation, where d is the number of dimensions.

    Args:
        parameters (str, optional): Parameter subset to use. Accepted entries are 'total', 'amplitude', or 'phase'. Defaults to 'total'.

    Returns:
        float: Average standard deviation ratio (posterior / prior).
    """

    # Define the parameter subset
    valid_parameters = {"total", "amplitude", "phase"}
    if parameters not in valid_parameters:
        raise ValueError(
            f"parameters must be one of {valid_parameters}, got {parameters}"
        )

    # Get the priors at knot frequencies
    priors_amplitude = np.transpose(
        [self.get_calibration_amplitude_error_priors(ifo) for ifo in self.detectors]
    )
    priors_phase = np.transpose(
        [self.get_calibration_phase_error_priors(ifo) for ifo in self.detectors]
    )
    priors = np.column_stack((priors_amplitude, priors_phase))

    # Get the posterior samples at knot frequencies
    posterior_amplitude = np.transpose(
        [
            self.get_calibration_amplitude_error_posterior_samples(ifo)
            for ifo in self.detectors
        ],
        axes=(2, 0, 1),
    )
    posterior_phase = np.transpose(
        [
            self.get_calibration_phase_error_posterior_samples(ifo)
            for ifo in self.detectors
        ],
        axes=(2, 0, 1),
    )
    posterior = np.column_stack((posterior_amplitude, posterior_phase))

    # Compute the priors and posterior volume for amplitude and phase
    priors_amplitude_standard_deviation = self.gaussian_prior_standard_deviation(
        np.concatenate(priors_amplitude, axis=None)
    )
    priors_phase_standard_deviation = self.gaussian_prior_standard_deviation(
        np.concatenate(priors_phase, axis=None)
    )
    priors_standard_deviation = self.gaussian_prior_standard_deviation(
        np.concatenate(priors, axis=None)
    )

    posterior_amplitude_standard_deviation = self.standard_deviation_from_samples(
        np.concatenate(posterior_amplitude, axis=0)
    )
    posterior_phase_standard_deviation = self.standard_deviation_from_samples(
        np.concatenate(posterior_phase, axis=0)
    )
    posterior_standard_deviation = self.standard_deviation_from_samples(
        np.concatenate(posterior, axis=0)
    )

    if parameters == "total":
        return posterior_standard_deviation / priors_standard_deviation
    elif parameters == "amplitude":
        return (
            posterior_amplitude_standard_deviation / priors_amplitude_standard_deviation
        )
    elif parameters == "phase":
        return posterior_phase_standard_deviation / priors_phase_standard_deviation


def get_calibration_amplitude_parameters(self, detector: str) -> np.ndarray:
    """Get the calibration amplitude parameter keys.

    Args:
        detector (str): Label of the detector.

    Returns:
        np.ndarray: An array of the calibration amplitude parameter keys.
    """
    return np.sort(
        [
            param
            for param in self.search_parameter_keys
            if f"recalib_{detector}_amplitude_" in param
        ]
    )


def get_calibration_phase_error_priors(self, detector: str) -> np.ndarray:
    """Get the priors of the calibration phase error.

    Args:
        detector (str): Label of the detector.

    Raises:
        ValueError: priors are not found.
        ValueError: Input priors are not understood.

    Returns:
        np.ndarray: Prior of the calibration phase error.
    """
    priors = getattr(self, "priors", False)
    if isinstance(priors, dict):
        phase_priors_params = self.get_calibration_phase_parameters(detector=detector)
        return np.array([priors[param] for param in phase_priors_params])
    elif priors is False:
        raise ValueError(f"priors are not found.")
    else:
        raise ValueError(f"Input priors={priors} not understood")


def get_calibration_phase_parameters(self, detector: str) -> np.ndarray:
    """Get the calibration phase parameter keys.

    Args:
        detector (str): Label of the detector.

    Returns:
        np.ndarray: An array of the calibration phase parameter keys.
    """
    return np.sort(
        [
            param
            for param in self.search_parameter_keys
            if f"recalib_{detector}_phase_" in param
        ]
    )


def get_calibration_amplitude_error_posterior_samples(
    self, detector: str
) -> np.ndarray:
    """Get the posterior samples of the calibration amplitude error of the detectors.

    Args:
        detector (str): Label of the detector.

    Returns:
        Dict: A dictionary of the posterior samples of the calibration amplitude error of the detectors.
    """
    parameters = self.get_calibration_amplitude_parameters(detector=detector)
    return np.column_stack([self.posterior[param] for param in parameters])


@property
def posterior(self) -> pd.DataFrame:
    """Get a pandas DataFrame of the posterior.

    Returns:
        pd.DataFrame: A pandas DataFrame of the posterior.
    """
    if self._posterior is None:
        self.samples_to_posterior(priors=self.priors)
    return self._posterior


@posterior.setter
def posterior(self, posterior: pd.DataFrame):
    """Set the posterior.

    Args:
        posterior (pd.DataFrame): A pandas DataFrame of the posterior.
    """
    self._posterior = posterior


def get_calibration_phase_error_posterior_samples(self, detector: str) -> np.ndarray:
    """Get the posterior samples of the calibration phase error of the detectors.

    Args:
        detector (str): Label of the detector.

    Returns:
        np.ndarray: Posterior samples of the calibration phase error.
    """
    parameters = self.get_calibration_phase_parameters(detector=detector)
    return np.column_stack([self.posterior[param] for param in parameters])


def gaussian_prior_standard_deviation(self, priors: np.ndarray) -> float:
    """Compute the priors standard deviation, given a set of gaussian priors.
    The priors standard deviation is defined as the product of the standard deviations of the gaussian priors.

    Args:
        priors (array-like):  List of bilby.core.prior.Gaussian priors

    Returns:
        float: The computed priors volume
    """
    return np.prod([p.sigma for p in priors])


def standard_deviation_from_samples(self, samples: np.ndarray) -> float:
    """
    The volume for a set of samples. The volume is defined as the square root of determinant of the sample covariance matrix.

    Args:
        samples (array-like):  List of samples

    Returns:
        float: The computed volume
    """
    covariance_matrix = np.cov(samples)
    if covariance_matrix.ndim == 0:
        return np.sqrt(covariance_matrix)
    else:
        return np.sqrt(np.linalg.det(covariance_matrix))


def get_calibration_amplitude_error_prior_samples(
    self, detector: str, n_samples: int = 10000
) -> np.ndarray:
    """Get the prior samples of the calibration amplitude error.

    Args:
        detector (str): Label of the detector.
        n_samples (int, optional): Number of samples. Defaults to 10000.

    Raises:
        ValueError: priors are not found.
        ValueError: Input priors are not understood.

    Returns:
        np.ndarray: Prior samples of the calibration amplitude error.
    """
    amp_priors = self.get_calibration_amplitude_error_priors(detector=detector)
    return np.transpose([prior.sample(n_samples) for prior in amp_priors])


def get_calibration_phase_error_prior_samples(
    self, detector: str, n_samples: int = 10000
) -> np.ndarray:
    """Get the prior samples of the calibration phase error.

    Args:
        detector (str): Label of the detector.
        n_samples (int, optional): Number of samples. Defaults to 10000.

    Raises:
        ValueError: priors are not found.
        ValueError: Input priors are not understood.

    Returns:
        np.ndarray: Prior samples of the calibration phase error.
    """
    phase_priors = self.get_calibration_phase_error_priors(detector=detector)
    return np.transpose([prior.sample(n_samples) for prior in phase_priors])


Result.detectors = detectors
Result.get_calibration_amplitude_error_priors = get_calibration_amplitude_error_priors
Result.compute_standard_deviation_ratio = compute_standard_deviation_ratio
Result.get_calibration_amplitude_parameters = get_calibration_amplitude_parameters
Result.get_calibration_phase_error_priors = get_calibration_phase_error_priors
Result.get_calibration_phase_parameters = get_calibration_phase_parameters
Result.get_calibration_amplitude_error_posterior_samples = (
    get_calibration_amplitude_error_posterior_samples
)
Result.posterior = posterior
Result.get_calibration_phase_error_posterior_samples = (
    get_calibration_phase_error_posterior_samples
)
Result.gaussian_prior_standard_deviation = gaussian_prior_standard_deviation
Result.standard_deviation_from_samples = standard_deviation_from_samples
Result.get_calibration_amplitude_error_prior_samples = (
    get_calibration_amplitude_error_prior_samples
)
Result.get_calibration_phase_error_prior_samples = (
    get_calibration_phase_error_prior_samples
)




standard_deviation_ratio_total = []
standard_deviation_ratio_amplitude = []
standard_deviation_ratio_phase = []

for f in tqdm(filename):
    result = read_in_result(f, result_class=Result)
    standard_deviation_ratio_total.append(
        result.compute_standard_deviation_ratio(parameters="total")
    )
    standard_deviation_ratio_amplitude.append(
        result.compute_standard_deviation_ratio(parameters="amplitude")
    )
    standard_deviation_ratio_phase.append(
        result.compute_standard_deviation_ratio(parameters="phase")
    )
standard_deviation_ratio_total = np.array(standard_deviation_ratio_total)
standard_deviation_ratio_amplitude = np.array(standard_deviation_ratio_amplitude)
standard_deviation_ratio_phase = np.array(standard_deviation_ratio_phase)




# network snr
injection_directory = (
    DATA_DIR / "injection_set"
)
df = pd.read_csv(f"{injection_directory}/BBH_injection_set_8Hz.csv", comment="#")
network_snr = df["network_SNR"].values[:N]
null_stream_snr = df["null_stream_SNR"].values[:N]




params = {
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
}
plt.rcParams.update(params)

colors = [
    "#FF7F00",
    "#33A02C",
    "#1F78B4",
]

# Compute the geometric mean
geometric_mean_total = standard_deviation_ratio_total ** (1 / 60)
geometric_mean_amplitude = standard_deviation_ratio_amplitude ** (1 / 30)
geometric_mean_phase = standard_deviation_ratio_phase ** (1 / 30)

fig = plt.figure(figsize=(8, 8 / 1.618))
ax = fig.add_subplot()
ax.axhline(1, ls="-.", c="k", lw=0.9, zorder=0)
ax.scatter(network_snr, geometric_mean_total, marker="o", color=colors[0])
ax.set_xlabel("Network SNR", labelpad=10, fontsize=18)
ax.set_ylabel(
    r"$\bar{\sigma}_\mathrm{posterior}$ / $\bar{\sigma}_\mathrm{prior}$",
    labelpad=12,
    fontsize=18,
)
# ax.set_ylim(top=1.025, bottom=0.63)
ax.set_axisbelow(True)
ax.grid(linestyle="--", linewidth=0.5, alpha=0.5)

# Interpolate null_stream SNR as a function of network SNR
null_from_net = interp1d(
    network_snr, null_stream_snr, kind="linear", fill_value="extrapolate"
)

# Apply to current xticks
bottom_xticks = ax.get_xticks()
top_labels = null_from_net(bottom_xticks)

# Create top x-axis
ax_top = ax.secondary_xaxis("top")
ax_top.set_xticks(bottom_xticks)
ax_top.set_xticklabels([f"{val:.1f}" for val in top_labels])
ax_top.set_xlabel("Null Stream SNR", fontsize=18, labelpad=10)
ax_top.tick_params(axis="x", labelsize=14)

# Add text and arrow
ax.text(
    120,
    0.996,
    "No Improvement",
    fontsize=16,
    color="k",
    backgroundcolor="white",
    fontweight="bold",
)
ax.text(
    290,
    0.844,
    "Improved Calibration Precision",
    fontsize=16,
    color="k",
    backgroundcolor="white",
    rotation="vertical",
    fontweight="bold",
)
ax.annotate(
    "",
    xy=(301, 0.83),
    xytext=(301, 0.996),
    arrowprops=dict(color="k", arrowstyle="->", linewidth=1.3),
)
ax.tick_params(axis="both", which="both", labelsize=14)
plt.savefig(
    OUTPUT_DIR / "average_standard_deviation_vs_network_snr_total.pdf",
    bbox_inches="tight",
)
plt.close()




np.savetxt(
    OUTPUT_DIR / "average_standard_deviation_vs_network_snr_total.txt",
    np.array([network_snr, null_stream_snr, geometric_mean_total]).T,
    header="network_snr null_stream_snr geometric_mean_total",
)


# ## FIG 2: Change of average standard deviation ratio vs number of signals



logger.info("FIG. 2")




N_signals = [2, 3]
run_directory = "PE_runs_BBH_injection_multiple_signals_8Hz"
result_dir_multiple_singals = DATA_DIR / run_directory
filename = [
    f"{result_dir_multiple_singals}/outdir_{n}signals/bbh_injection_result.json"
    for n in N_signals
]

# volume ratio at knot frequencies
geometric_mean_total_multiple_signals = []
for f in tqdm(filename):
    result = read_in_result(f, result_class=Result)
    geometric_mean_total_multiple_signals.append(
        result.compute_standard_deviation_ratio(parameters="total")
    )
geometric_mean_total_multiple_signals = np.array(
    geometric_mean_total_multiple_signals
) ** (1 / 60)




colors = [
    "#FF7F00",
    "#33A02C",
    "#1F78B4",
]

# Compute thge geometric mean
fig = plt.figure(figsize=(8, 8 / 1.618))

ax = fig.subplots()
ax.axhline(1, ls="-.", c="k", lw=0.9, zorder=0)
ax.scatter(1, geometric_mean_total[-1], s=120, marker="o", color=colors[0])
ax.scatter(
    2, geometric_mean_total_multiple_signals[0], s=120, marker="o", color=colors[1]
)
ax.scatter(
    3, geometric_mean_total_multiple_signals[1], s=120, marker="o", color=colors[2]
)
ax.set_ylabel(
    r"$\bar{\sigma}_\mathrm{posterior}$ / $\bar{\sigma}_\mathrm{prior}$",
    labelpad=12,
    fontsize=18,
)
ax.set_xticks(ticks=[1, 2, 3], labels=["1 signal", "2 signals", "3 signals"])
ax.tick_params(axis="both", labelsize=16)
ax.yaxis.set_major_formatter("{x:.2f}")
ax.set_xlim(left=0.5, right=3.5)
ax.set_ylim(top=1.02, bottom=0.6)
pos = ax.get_position()
new_pos = [pos.x0, pos.y0 + 0.05, pos.width, pos.height]
ax.set_position(new_pos)
ax.set_axisbelow(True)
ax.grid(linestyle="--", linewidth=0.5, alpha=0.5)

ax.text(
    1.6,
    0.994,
    "No Improvement",
    fontsize=16,
    color="k",
    backgroundcolor="white",
    fontweight="bold",
)
ax.text(
    2.83,
    0.66,
    "Improved Calibration Precision",
    fontsize=16,
    color="k",
    backgroundcolor="white",
    rotation="vertical",
    fontweight="bold",
)
ax.annotate(
    "",
    xy=(3, 0.66),
    xytext=(3, 0.996),
    arrowprops=dict(color="k", arrowstyle="->", linewidth=1.3),
)

plt.savefig(
    OUTPUT_DIR / "average_standard_deviation_vs_number_of_signals_total.pdf",
    bbox_inches="tight",
)
plt.close()




values = np.array(
    [
        geometric_mean_total[-1],
        *geometric_mean_total_multiple_signals,
    ]
)
np.savetxt(
    OUTPUT_DIR / "average_standard_deviation_vs_number_of_signals_total.txt",
    np.array([[1, 2, 3], values, 1 - values]).T,
    header="number_of_signals geometric_mean_total one_minus_geometric_mean_total",
)


# ### FIG.3: Distribution of the relative calibration error at 8 Hz



logger.info("FIG. 3")




result_dir = (
    DATA_DIR
)
filenames = [
    f"{result_dir}/PE_runs_BBH_injection_varying_SNR_8Hz/outdir_14/bbh_injection_result.json",
    f"{result_dir}/PE_runs_BBH_injection_multiple_signals_8Hz/outdir_2signals/bbh_injection_result.json",
    f"{result_dir}/PE_runs_BBH_injection_multiple_signals_8Hz/outdir_3signals/bbh_injection_result.json",
]




result_list = []
for f in tqdm(filenames):
    result_list.append(read_in_result(f, result_class=Result))




def compute_relative_calibration_amplitude_error(
    amplitude_error_samples_1, amplitude_error_samples_2
):
    """Compute the relative calibration amplitude error between two sets of amplitude error samples.
    The relative calibration amplitude error is defined as
    (1 + amplitude_error_samples_1) / (1 + amplitude_error_samples_2).

    Args:
        amplitude_error_samples_1 (array-like):  List of amplitude error samples from the first set.
        amplitude_error_samples_2 (array-like):  List of amplitude error samples from the second set.

    Returns:
        float: The computed relative calibration amplitude error.
    """
    return (1 + amplitude_error_samples_1) / (1 + amplitude_error_samples_2)


def compute_relative_calibration_phase_error(
    phase_error_samples_1, phase_error_samples_2
):
    """Compute the relative calibration phase error between two sets of phase error samples.
    The relative calibration phase error is defined as
    phase_error_samples_1 - phase_error_samples_2.

    Args:
        phase_error_samples_1 (array-like):  List of phase error samples from the first set.
        phase_error_samples_2 (array-like):  List of phase error samples from the second set.

    Returns:
        float: The computed relative calibration phase error.
    """
    return spline_angle_xform(phase_error_samples_1 - phase_error_samples_2)




detector_reference = "ET1"
detector_names = ["ET2", "ET3"]
freq_knot = 3




relative_posterior_dict = {"ET2": [], "ET3": []}
relative_prior_dict = {"ET2": [], "ET3": []}
relative_injection_dict = {"ET2": [], "ET3": []}




for result in tqdm(result_list):
    amplitude_error_samples_2 = (
        result.get_calibration_amplitude_error_posterior_samples(
            detector=detector_reference
        )[:, freq_knot]
    )
    injected_amplitude_2 = result.injection_parameters[0][
        f"recalib_{detector_reference}_amplitude_{freq_knot}"
    ]

    phase_error_samples_2 = result.get_calibration_phase_error_posterior_samples(
        detector=detector_reference
    )[:, freq_knot]
    injected_phase_2 = result.injection_parameters[0][
        f"recalib_{detector_reference}_phase_{freq_knot}"
    ]

    for det in detector_names:
        # Amplitude
        amplitude_error_samples_1 = (
            result.get_calibration_amplitude_error_posterior_samples(detector=det)[
                :, freq_knot
            ]
        )
        relative_amplitude_error_samples = compute_relative_calibration_amplitude_error(
            amplitude_error_samples_1, amplitude_error_samples_2
        )

        injected_amplitude_1 = result.injection_parameters[0][
            f"recalib_{det}_amplitude_{freq_knot}"
        ]
        relative_injected_amplitude = compute_relative_calibration_amplitude_error(
            injected_amplitude_1, injected_amplitude_2
        )

        # Phase
        phase_error_samples_1 = result.get_calibration_phase_error_posterior_samples(
            detector=det
        )[:, freq_knot]
        relative_phase_error_samples = compute_relative_calibration_phase_error(
            phase_error_samples_1, phase_error_samples_2
        )

        injected_phase_1 = result.injection_parameters[0][
            f"recalib_{det}_phase_{freq_knot}"
        ]
        relative_injected_phase = compute_relative_calibration_phase_error(
            injected_phase_1, injected_phase_2
        )

        # Store the results
        relative_posterior_dict[det].append(
            {
                "amplitude": relative_amplitude_error_samples,
                "phase": relative_phase_error_samples,
            }
        )
        relative_injection_dict[det].append(
            {"amplitude": relative_injected_amplitude, "phase": relative_injected_phase}
        )

# Build the prior ratio distribution
prior_amplitude_2 = result_list[0].get_calibration_amplitude_error_prior_samples(
    detector=detector_reference, n_samples=10000
)[:, freq_knot]
prior_phase_2 = result_list[0].get_calibration_phase_error_prior_samples(
    detector=detector_reference, n_samples=10000
)[:, freq_knot]
for det in tqdm(detector_names):
    prior_amplitude_1 = result_list[0].get_calibration_amplitude_error_prior_samples(
        detector=det, n_samples=10000
    )[:, freq_knot]
    relative_prior_amplitude_samples = compute_relative_calibration_amplitude_error(
        prior_amplitude_1, prior_amplitude_2
    )

    prior_phase_1 = result_list[0].get_calibration_phase_error_prior_samples(
        detector=det, n_samples=10000
    )[:, freq_knot]
    relative_prior_phase = compute_relative_calibration_phase_error(
        prior_phase_1, prior_phase_2
    )
    relative_prior_dict[det].append(
        {"amplitude": relative_prior_amplitude_samples, "phase": relative_prior_phase}
    )




fontsize = 35
fontsize_title = 42
fontsize_ticks = 20
fontsize_legend = 35
show_priors = True

# TeX parameters
params = {
    "axes.labelsize": fontsize,
    "axes.titlesize": fontsize_title,
    "xtick.labelsize": fontsize_ticks,
    "ytick.labelsize": fontsize_ticks,
}
plt.rcParams.update(params)




# Define the labels and the levels
labels = ["1 signal", "2 signals", "3 signals", "Prior", "Injected"]
level = [0.9]

ax_labels = ["Amplitude Ratio", "Phase Difference (deg)"]
colors = [
    "#FF7F00",
    "#33A02C",
    "#1F78B4",
]
corner_kwargs = dict(
    bins=50,
    show_titles=False,
    levels=level,
    smooth=0.9,
    plot_datapoints=False,
    plot_density=False,
    labelpad=-0.05,
)
hist_kwargs = dict(density=True, linewidth=2, histtype="step", alpha=0.7)




figure, ax = plt.subplots(2, 2, figsize=(10, 10))
# corner_kwargs["color"] = 'darkgrey'
# hist_kwargs["color"] = 'darkgrey'
# hist_kwargs["edgecolor"] = 'darkgrey'

corner_kwargs["plot_contours"] = True
corner_kwargs["fill_contours"] = False
corner_kwargs["contour_kwargs"] = dict(linewidths=3)

# Plot the prior
sample_prior = np.transpose(
    [relative_prior_dict[det][0]["amplitude"], relative_prior_dict[det][0]["phase"]]
)

corner_kwargs["color"] = "darkgrey"
hist_kwargs["color"] = "darkgrey"
hist_kwargs["edgecolor"] = "darkgrey"
corner.corner(
    sample_prior,
    labels=ax_labels,
    fig=figure,
    weights=None,
    label="Prior",
    hist_kwargs=hist_kwargs,
    label_kwargs={"fontsize": 20},
    truths=[
        relative_injection_dict["ET2"][0]["amplitude"],
        relative_injection_dict["ET2"][0]["phase"],
    ],
    truth_color="k",
    **corner_kwargs,
)
for i, posterior in enumerate(relative_posterior_dict["ET2"]):

    sample = np.transpose([posterior["amplitude"], posterior["phase"]])

    corner_kwargs["color"] = colors[i]
    hist_kwargs["color"] = colors[i]
    hist_kwargs["edgecolor"] = colors[i]

    corner_kwargs["plot_contours"] = True
    corner_kwargs["fill_contours"] = False
    corner_kwargs["contour_kwargs"] = dict(linewidths=3)

    corner.corner(
        sample,
        labels=ax_labels,
        fig=figure,
        weights=None,
        label=labels[i],
        hist_kwargs=hist_kwargs,
        label_kwargs={"fontsize": 20},
        **corner_kwargs,
    )
legend_handles = [
    mlines.Line2D([], [], color=colors[0], linewidth=8, label=labels[0]),
    mlines.Line2D([], [], color=colors[1], linewidth=8, label=labels[1]),
    mlines.Line2D([], [], color=colors[2], linewidth=8, label=labels[2]),
    mlines.Line2D([], [], color="darkgrey", linewidth=8, label="Prior"),
    mlines.Line2D([], [], color="k", ls="-", linewidth=4, label="Injected"),
]
figure.legend(
    handles=legend_handles,
    labels=labels,
    loc="upper left",
    ncols=2,
    bbox_to_anchor=(0.565, 0.85),
    fontsize=18,
)
ax[1, 0].tick_params(axis="both", labelsize=18)
ax[1, 1].tick_params(axis="both", labelsize=18)
figure.text(s="ET2/ET1", fontsize=25, x=0.68, y=0.88)
plt.savefig(
    OUTPUT_DIR / "corner_relative_calibration_ET2_ET1_32_Hz.pdf", bbox_inches="tight"
)
plt.close()




figure, ax = plt.subplots(2, 2, figsize=(10, 10))
# corner_kwargs["color"] = 'darkgrey'
# hist_kwargs["color"] = 'darkgrey'
# hist_kwargs["edgecolor"] = 'darkgrey'

corner_kwargs["plot_contours"] = True
corner_kwargs["fill_contours"] = False
corner_kwargs["contour_kwargs"] = dict(linewidths=3)

# Plot the prior
sample_prior = np.transpose(
    [relative_prior_dict[det][0]["amplitude"], relative_prior_dict[det][0]["phase"]]
)

corner_kwargs["color"] = "darkgrey"
hist_kwargs["color"] = "darkgrey"
hist_kwargs["edgecolor"] = "darkgrey"
corner.corner(
    sample_prior,
    labels=ax_labels,
    fig=figure,
    weights=None,
    label="Prior",
    hist_kwargs=hist_kwargs,
    label_kwargs={"fontsize": 20},
    truths=[
        relative_injection_dict["ET3"][0]["amplitude"],
        relative_injection_dict["ET3"][0]["phase"],
    ],
    truth_color="k",
    **corner_kwargs,
)
for i, posterior in enumerate(relative_posterior_dict["ET3"]):

    sample = np.transpose([posterior["amplitude"], posterior["phase"]])

    corner_kwargs["color"] = colors[i]
    hist_kwargs["color"] = colors[i]
    hist_kwargs["edgecolor"] = colors[i]

    corner_kwargs["plot_contours"] = True
    corner_kwargs["fill_contours"] = False
    corner_kwargs["contour_kwargs"] = dict(linewidths=3)

    corner.corner(
        sample,
        labels=ax_labels,
        fig=figure,
        weights=None,
        label=labels[i],
        hist_kwargs=hist_kwargs,
        label_kwargs={"fontsize": 20},
        **corner_kwargs,
    )
legend_handles = [
    mlines.Line2D([], [], color=colors[0], linewidth=8, label=labels[0]),
    mlines.Line2D([], [], color=colors[1], linewidth=8, label=labels[1]),
    mlines.Line2D([], [], color=colors[2], linewidth=8, label=labels[2]),
    mlines.Line2D([], [], color="darkgrey", linewidth=8, label="Prior"),
    mlines.Line2D([], [], color="k", ls="-", linewidth=4, label="Injected"),
]
figure.legend(
    handles=legend_handles,
    labels=labels,
    loc="upper left",
    ncols=2,
    bbox_to_anchor=(0.565, 0.85),
    fontsize=18,
)
ax[1, 0].tick_params(axis="both", labelsize=18)
ax[1, 1].tick_params(axis="both", labelsize=18)
figure.text(s="ET3/ET1", fontsize=25, x=0.68, y=0.88)
plt.savefig(
    OUTPUT_DIR / "corner_relative_calibration_ET3_ET1_32_Hz.pdf", bbox_inches="tight"
)
plt.close()


# ## Supplemental Material

# ### FIG. 4: Injection calibration errors



logger.info("FIG. 4")




result_file = (
    DATA_DIR
    / "PE_runs_BBH_injection_varying_SNR_8Hz/outdir_10/bbh_injection_result.json"
)
frequency_array = np.arange(32 * 1024 // 2 + 1) / 32
masked_frequency_array = frequency_array[frequency_array >= 8]




result = bilby.result.read_in_result(filename=result_file)
injection_parameters = result.injection_parameters[0]




et1_cubic_spline = CubicSpline(
    prefix="recalib_ET1_", minimum_frequency=8, maximum_frequency=512, n_points=10
)
et2_cubic_spline = CubicSpline(
    prefix="recalib_ET2_", minimum_frequency=8, maximum_frequency=512, n_points=10
)
et3_cubic_spline = CubicSpline(
    prefix="recalib_ET3_", minimum_frequency=8, maximum_frequency=512, n_points=10
)




et1_calibration_error = et1_cubic_spline.get_calibration_factor(
    masked_frequency_array, **injection_parameters
)
et2_calibration_error = et2_cubic_spline.get_calibration_factor(
    masked_frequency_array, **injection_parameters
)
et3_calibration_error = et3_cubic_spline.get_calibration_factor(
    masked_frequency_array, **injection_parameters
)




fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 10 / 1.618))
axes[0].semilogx(masked_frequency_array, np.abs(et1_calibration_error) - 1, label="ET1")
axes[0].semilogx(masked_frequency_array, np.abs(et2_calibration_error) - 1, label="ET2")
axes[0].semilogx(masked_frequency_array, np.abs(et3_calibration_error) - 1, label="ET3")
axes[0].legend(fontsize=18, loc="upper right", ncol=3)
axes[0].set_ylabel("Amplitude Error", fontsize=20)
axes[0].set_ylim(-0.3, 0.3)
axes[0].tick_params(axis="both", labelsize=18)

axes[1].semilogx(
    masked_frequency_array, np.angle(et1_calibration_error) * 180 / np.pi, label="ET1"
)
axes[1].semilogx(
    masked_frequency_array, np.angle(et2_calibration_error) * 180 / np.pi, label="ET2"
)
axes[1].semilogx(
    masked_frequency_array, np.angle(et3_calibration_error) * 180 / np.pi, label="ET3"
)
axes[1].set_ylim(-15, 15)
axes[1].set_ylabel("Phase Error (deg)", fontsize=20)
axes[1].legend(fontsize=18, loc="upper right", ncol=3)
axes[1].set_xlabel("Frequency (Hz)", fontsize=20)
axes[1].tick_params(axis="both", labelsize=18)
plt.savefig(OUTPUT_DIR / "injection_calibration_error.pdf", bbox_inches="tight")
plt.close()


# ## FIG. 5: Calibration error envelopes comparing prior and posterior for the 3-signal case



logger.info("FIG. 5")




result_dir = (
    DATA_DIR
)
filenames = [
    f"{result_dir}/PE_runs_BBH_injection_varying_SNR_8Hz/outdir_14/bbh_injection_result.json",
    f"{result_dir}/PE_runs_BBH_injection_multiple_signals_8Hz/outdir_2signals/bbh_injection_result.json",
    f"{result_dir}/PE_runs_BBH_injection_multiple_signals_8Hz/outdir_3signals/bbh_injection_result.json",
]


# ### Prior Distribution



# Plot the prior distribution
result = bilby.result.read_in_result(filename=filenames[0])




def get_prior_calibration_envelope(
    result_file: str,
    reference_detector: str,
    detectors: list,
    frequency_array: np.ndarray,
    minimum_frequency: float,
    maximum_frequency: float,
    n_points: int,
    n_samples: int,
    q: list,
) -> dict:
    def get_calibration_samples(
        result_file: str,
        detector: str,
        frequency_array: np.ndarray,
        minimum_frequency: float,
        maximum_frequency: float,
        n_points: int,
        n_samples: int,
    ) -> np.ndarray:

        result = bilby.result.read_in_result(result_file)
        cubic_spline = CubicSpline(
            prefix=f"recalib_{detector}_",
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            n_points=n_points,
        )

        amplitude_error_samples = result.get_calibration_amplitude_error_prior_samples(
            detector=detector, n_samples=n_samples
        )
        phase_error_samples = result.get_calibration_phase_error_prior_samples(
            detector=detector, n_samples=n_samples
        )

        calibration_error_samples = []

        for i in tqdm(range(n_samples)):
            calibration_error = cubic_spline.get_calibration_factor(
                frequency_array,
                **{
                    f"recalib_{detector}_amplitude_{j}": amplitude_error_samples[i, j]
                    for j in range(n_points)
                },
                **{
                    f"recalib_{detector}_phase_{j}": phase_error_samples[i, j]
                    for j in range(n_points)
                },
            )
            calibration_error_samples.append(calibration_error)

        calibration_error_samples = np.array(calibration_error_samples)
        return calibration_error_samples

    calibration_error_samples_reference = get_calibration_samples(
        result_file=result_file,
        detector=reference_detector,
        frequency_array=frequency_array,
        minimum_frequency=minimum_frequency,
        maximum_frequency=maximum_frequency,
        n_points=n_points,
        n_samples=n_samples,
    )

    output = {}

    for detector in detectors:
        calibration_error_samples = get_calibration_samples(
            result_file=result_file,
            detector=detector,
            frequency_array=frequency_array,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            n_points=n_points,
            n_samples=n_samples,
        )

        relative_calibration_error_samples = (
            calibration_error_samples / calibration_error_samples_reference
        )

        relative_amplitude_error_samples = np.abs(relative_calibration_error_samples)
        relative_phase_error_samples = (
            np.angle(relative_calibration_error_samples) * 180 / np.pi
        )

        output[detector] = {
            "amplitude": np.quantile(relative_amplitude_error_samples, q, axis=0),
            "phase": np.quantile(relative_phase_error_samples, q, axis=0),
        }

    return output




n_samples = 10000
minimum_freuquency = 8
maximum_frequency = 512
n_points = 10
frequency_array = np.arange(32 * 1024 // 2 + 1) / 32
masked_frequency_array = frequency_array[frequency_array >= 8]

calibration_error_envelope_prior = get_prior_calibration_envelope(
    result_file=filenames[0],
    reference_detector="ET1",
    detectors=["ET2", "ET3"],
    frequency_array=masked_frequency_array,
    minimum_frequency=minimum_freuquency,
    maximum_frequency=maximum_frequency,
    n_points=n_points,
    n_samples=n_samples,
    q=[0.05, 0.95],
)


# ### Posterior Distribution



def get_posterior_calibration_envelope(
    result_file: str,
    reference_detector: str,
    detectors: list,
    frequency_array: np.ndarray,
    minimum_frequency: float,
    maximum_frequency: float,
    n_points: int,
    q: list,
) -> dict:
    def get_calibration_samples(
        result_file: str,
        detector: str,
        frequency_array: np.ndarray,
        minimum_frequency: float,
        maximum_frequency: float,
        n_points: int,
    ) -> np.ndarray:

        result = bilby.result.read_in_result(result_file)
        cubic_spline = CubicSpline(
            prefix=f"recalib_{detector}_",
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            n_points=n_points,
        )

        amplitude_error_samples = (
            result.get_calibration_amplitude_error_posterior_samples(detector=detector)
        )
        phase_error_samples = result.get_calibration_phase_error_posterior_samples(
            detector=detector
        )

        calibration_error_samples = []

        for i in tqdm(range(len(amplitude_error_samples))):
            calibration_error = cubic_spline.get_calibration_factor(
                frequency_array,
                **{
                    f"recalib_{detector}_amplitude_{j}": amplitude_error_samples[i, j]
                    for j in range(n_points)
                },
                **{
                    f"recalib_{detector}_phase_{j}": phase_error_samples[i, j]
                    for j in range(n_points)
                },
            )
            calibration_error_samples.append(calibration_error)

        calibration_error_samples = np.array(calibration_error_samples)
        return calibration_error_samples

    calibration_error_samples_reference = get_calibration_samples(
        result_file=result_file,
        detector=reference_detector,
        frequency_array=frequency_array,
        minimum_frequency=minimum_frequency,
        maximum_frequency=maximum_frequency,
        n_points=n_points,
    )

    output = {}

    for detector in detectors:
        calibration_error_samples = get_calibration_samples(
            result_file=result_file,
            detector=detector,
            frequency_array=frequency_array,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            n_points=n_points,
        )

        relative_calibration_error_samples = (
            calibration_error_samples / calibration_error_samples_reference
        )

        relative_amplitude_error_samples = np.abs(relative_calibration_error_samples)
        relative_phase_error_samples = (
            np.angle(relative_calibration_error_samples) * 180 / np.pi
        )

        output[detector] = {
            "amplitude": np.quantile(relative_amplitude_error_samples, q, axis=0),
            "phase": np.quantile(relative_phase_error_samples, q, axis=0),
        }

    return output




calibration_error_envelope_posterior_1_signal = get_posterior_calibration_envelope(
    result_file=filenames[0],
    reference_detector="ET1",
    detectors=["ET2", "ET3"],
    frequency_array=masked_frequency_array,
    minimum_frequency=minimum_freuquency,
    maximum_frequency=maximum_frequency,
    n_points=n_points,
    q=[0.05, 0.95],
)
calibration_error_envelope_posterior_2_signal = get_posterior_calibration_envelope(
    result_file=filenames[1],
    reference_detector="ET1",
    detectors=["ET2", "ET3"],
    frequency_array=masked_frequency_array,
    minimum_frequency=minimum_freuquency,
    maximum_frequency=maximum_frequency,
    n_points=n_points,
    q=[0.05, 0.95],
)
calibration_error_envelope_posterior_3_signal = get_posterior_calibration_envelope(
    result_file=filenames[2],
    reference_detector="ET1",
    detectors=["ET2", "ET3"],
    frequency_array=masked_frequency_array,
    minimum_frequency=minimum_freuquency,
    maximum_frequency=maximum_frequency,
    n_points=n_points,
    q=[0.05, 0.95],
)




def get_injected_relative_calibration_error(
    result_file: str,
    reference_detector: str,
    detectors: list,
    frequency_array: np.ndarray,
    minimum_frequency: float,
    maximum_frequency: float,
    n_points: int,
) -> dict:
    def get_calibration_error(
        result_file: str,
        detector: str,
        frequency_array: np.ndarray,
        minimum_frequency: float,
        maximum_frequency: float,
        n_points: int,
    ) -> np.ndarray:

        result = bilby.result.read_in_result(result_file)
        injection_parameters = result.injection_parameters[0]
        cubic_spline = CubicSpline(
            prefix=f"recalib_{detector}_",
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            n_points=n_points,
        )
        calibration_error = cubic_spline.get_calibration_factor(
            frequency_array, **injection_parameters
        )
        return calibration_error

    calibration_error_reference = get_calibration_error(
        result_file=result_file,
        detector=reference_detector,
        frequency_array=frequency_array,
        minimum_frequency=minimum_frequency,
        maximum_frequency=maximum_frequency,
        n_points=n_points,
    )
    output = {}
    for detector in detectors:
        calibration_error = get_calibration_error(
            result_file=result_file,
            detector=detector,
            frequency_array=frequency_array,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            n_points=n_points,
        )

        relative_calibration_error = calibration_error / calibration_error_reference

        relative_amplitude_error = np.abs(relative_calibration_error)
        relative_phase_error = np.angle(relative_calibration_error) * 180 / np.pi

        output[detector] = {
            "amplitude": relative_amplitude_error,
            "phase": relative_phase_error,
        }
    return output




calibration_error_injected = get_injected_relative_calibration_error(
    result_file=filenames[0],
    reference_detector="ET1",
    detectors=["ET2", "ET3"],
    frequency_array=masked_frequency_array,
    minimum_frequency=minimum_freuquency,
    maximum_frequency=maximum_frequency,
    n_points=n_points,
)




fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 10 / 1.618))

axes[0].fill_between(
    masked_frequency_array,
    calibration_error_envelope_prior["ET2"]["amplitude"][0],
    calibration_error_envelope_prior["ET2"]["amplitude"][1],
    color="darkgrey",
    alpha=0.3,
    label="Prior 90\% CI",
)
axes[0].fill_between(
    masked_frequency_array,
    calibration_error_envelope_posterior_3_signal["ET2"]["amplitude"][0],
    calibration_error_envelope_posterior_3_signal["ET2"]["amplitude"][1],
    color="#1F78B4",
    alpha=0.6,
    label="Posterior 90\% CI",
)
axes[0].plot(
    masked_frequency_array,
    calibration_error_injected["ET2"]["amplitude"],
    color="k",
    ls="--",
    lw=2,
    label="Injected",
)
axes[0].set_xscale("log")
axes[0].set_ylabel("Amplitude Ratio", fontsize=20)
axes[0].set_xlim(8, 512)
# axes[0].set_ylim(0.18, 1.82)
axes[0].tick_params(axis="both", labelsize=18)
axes[0].legend(fontsize=18, loc="upper right")
axes[0].set_title("ET2 / ET1", fontsize=20)

axes[1].fill_between(
    masked_frequency_array,
    calibration_error_envelope_prior["ET2"]["phase"][0],
    calibration_error_envelope_prior["ET2"]["phase"][1],
    color="darkgrey",
    alpha=0.3,
    label="Prior 90\% CI",
)
axes[1].fill_between(
    masked_frequency_array,
    calibration_error_envelope_posterior_3_signal["ET2"]["phase"][0],
    calibration_error_envelope_posterior_3_signal["ET2"]["phase"][1],
    color="#1F78B4",
    alpha=0.6,
    label="Posterior 90\% CI",
)
axes[1].plot(
    masked_frequency_array,
    calibration_error_injected["ET2"]["phase"],
    color="k",
    ls="--",
    lw=2,
    label="Injected",
)
axes[1].set_xscale("log")
axes[1].set_xlabel("Frequency (Hz)", fontsize=20)
axes[1].set_ylabel("Phase Difference (deg)", fontsize=20)
axes[1].set_xlim(8, 512)
# axes[1].set_ylim(-22, 22)
axes[1].tick_params(axis="both", labelsize=18)
# axes[1].legend(fontsize=15, loc='upper right')
plt.savefig(
    OUTPUT_DIR / "calibration_envelope_ET2_ET1_3_signals.pdf", bbox_inches="tight"
)
plt.close()




fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 10 / 1.618))

axes[0].fill_between(
    masked_frequency_array,
    calibration_error_envelope_prior["ET3"]["amplitude"][0],
    calibration_error_envelope_prior["ET3"]["amplitude"][1],
    color="darkgrey",
    alpha=0.3,
    label="Prior 90\% CI",
)
axes[0].fill_between(
    masked_frequency_array,
    calibration_error_envelope_posterior_3_signal["ET3"]["amplitude"][0],
    calibration_error_envelope_posterior_3_signal["ET3"]["amplitude"][1],
    color="#1F78B4",
    alpha=0.6,
    label="Posterior 90\% CI",
)
axes[0].plot(
    masked_frequency_array,
    calibration_error_injected["ET3"]["amplitude"],
    color="k",
    ls="--",
    lw=2,
    label="Injected",
)
axes[0].set_xscale("log")
axes[0].set_ylabel("Amplitude Ratio", fontsize=20)
axes[0].set_xlim(8, 512)
# axes[0].set_ylim(0.18, 1.82)
axes[0].tick_params(axis="both", labelsize=18)
axes[0].set_title("ET3 / ET1", fontsize=20)
# axes[0].legend(fontsize=18, loc='upper right')

axes[1].fill_between(
    masked_frequency_array,
    calibration_error_envelope_prior["ET3"]["phase"][0],
    calibration_error_envelope_prior["ET3"]["phase"][1],
    color="darkgrey",
    alpha=0.3,
    label="Prior 90\% CI",
)
axes[1].fill_between(
    masked_frequency_array,
    calibration_error_envelope_posterior_3_signal["ET3"]["phase"][0],
    calibration_error_envelope_posterior_3_signal["ET3"]["phase"][1],
    color="#1F78B4",
    alpha=0.6,
    label="Posterior 90\% CI",
)
axes[1].plot(
    masked_frequency_array,
    calibration_error_injected["ET3"]["phase"],
    color="k",
    ls="--",
    lw=2,
    label="Injected",
)
axes[1].set_xscale("log")
axes[1].set_xlabel("Frequency (Hz)", fontsize=20)
axes[1].set_ylabel("Phase Difference (deg)", fontsize=20)
axes[1].set_xlim(8, 512)
# axes[1].set_ylim(-22, 22)
axes[1].tick_params(axis="both", labelsize=18)
# axes[1].legend(fontsize=18)
plt.savefig(
    OUTPUT_DIR / "calibration_envelope_ET3_ET1_3_signals.pdf", bbox_inches="tight"
)
plt.close()


