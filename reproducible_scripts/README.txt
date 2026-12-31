SpatChat scientific reproduction

Create an isolated Python environment using the Python version and numerical
package versions in requirements.txt. The archive contains the scientific
runtime maintained by the room. It does not need the room, a map server,
credentials, inference or external input.

Run python reproduce.py to recreate all methods in this analysis. To replay a
single method, use python METHOD_reproduce.txt or rename that file to .py.
By default the runner reads the bundled input_data.csv and repro_config.json
and writes to reproduced_outputs. Use --input, --config and --output to change
these paths. Outputs must be written to an empty directory.

The settings file records the parameters and contour levels used by this
analysis. Raster coordinates are in the estimator's projected CRS, with
distances in meters. GeoJSON is exported in WGS84 and areas in square kilometers.
Package and platform versions can affect last-bit numerical and plot rendering
results. Treat the original archive and its analysis.json as the run record.
