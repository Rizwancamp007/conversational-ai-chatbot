# One worker on purpose: sessions live in memory, so a single worker
# keeps a whole conversation on one process. (A shared store is the
# upgrade if the bot ever needs more workers.) Threads handle
# overlapping requests; the model loads lazily on the first chat.
bind = "0.0.0.0:8000"
workers = 1
threads = 4
timeout = 120
accesslog = "-"
errorlog = "-"
