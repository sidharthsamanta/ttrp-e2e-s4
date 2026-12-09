# H service reflection

The HTTP service reads the same exact probabilities as the CSV. A missing customer gives HTTP 404, invalid input gives 422, and GET /model reports the actual data and model hashes from the run. Tests exercise the unchanged batch and scoring contract.
