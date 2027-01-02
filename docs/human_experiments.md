# Real-time human experiments

**Server**, on the GPU machine, after `prepare_assets.py`:

```bash
python server/improved_experiment.py --port 45525
```

**Client**, on the machine that shows the images:

```bash
pip install -r client/requirements.txt
```

```bash
python client/client.py --server_ip <server address> --port 45525
```

The experiment starts when the client connects. The participant types a rating from 0 to 1 and presses Enter.

- The client reads EEG from a Neuracle amplifier through its data service on `127.0.0.1:8712` and sends triggers through `COM3`. For other hardware, change `EEGModel` in [`client/pygame_utils.py`](../client/pygame_utils.py).
- The semantic feature uses 17 channels, picked by name from the order in `NEURACLE_CHANNELS` ([`server/server_utils.py`](../server/server_utils.py)). If your recording has another channel order, change this list. The first release read the wrong rows; see [Changes](changes.md).
- To try the experiment without EEG, add `--no_eeg` to **both** commands. Images are then optimized for the ratings.
- Target image, image folder and number of rounds are [settings](generation.md#settings) of the server.
- To shorten the wait between rounds, start the server with `--generator turbo` ([SDXL-Turbo](generation.md#image-generator)). On an RTX 4090, a round with guidance then takes about 16 s instead of 29 s. The experiments of the paper used the default, SDXL-Lightning.
- Set `MINDPILOT_OUTPUT_DIR` to a separate folder for each session. Use anonymous participant IDs such as `p01_s1`, never names.
- The server has no login. Run it only on a trusted network.
