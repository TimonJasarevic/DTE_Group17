"""Student 2 MQTT integration with Student 1's snapshot/clock contract.

Run: python src/twin_consumer.py (Docker Compose uses MQTT_HOST=mosquitto).
Consumes metropt/apu/snapshot and ML predictions; does not overwrite Student 1 replay.
Publishes retained metropt/twin/state. Optionally writes HTML/RDF previews.
"""
import json
import logging
import os
import time
from pathlib import Path

import paho.mqtt.client as mqtt

if __package__:
    from . import contract as c
    from .twin_adapter import TwinProcessor
    from .apu_visualization import render_apu_html
    from .knowledge_graph import APUKnowledgeGraph
else:
    import contract as c
    from twin_adapter import TwinProcessor
    from apu_visualization import render_apu_html
    from knowledge_graph import APUKnowledgeGraph

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
LOG = logging.getLogger('twin-consumer')


def load_json(path):
    if not path:
        return None
    file = Path(path)
    if not file.is_file():
        LOG.warning('Missing calibration %s; corresponding alert type disabled', file)
        return None
    return json.loads(file.read_text(encoding='utf-8'))


class TwinSubscriber:
    def __init__(self):
        self.processor = self.new_processor()
        self.output = Path(os.getenv('TWIN_PREVIEW_DIR', 'output/student2/live'))
        self.write_preview = os.getenv('TWIN_WRITE_PREVIEW', '1') == '1'
        self.write_graph = os.getenv('TWIN_WRITE_RDF', '0') == '1'
        self.preview_interval = float(os.getenv('TWIN_PREVIEW_INTERVAL_S', '2'))
        self.publish_interval = float(os.getenv('TWIN_PUBLISH_INTERVAL_S', '0.5'))
        self.last_published = 0.0
        self.last_preview = 0.0
        self.last_signature = None
        self.latest_status = 'awaiting_replay'
        self.graph = APUKnowledgeGraph() if self.write_graph else None
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id='metropt-student2-twin')
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_disconnect = self.on_disconnect

    def new_processor(self):
        """A fresh twin state (also used when a new replay run starts)."""
        return TwinProcessor(
            offset=os.getenv('METROPT_TIMESTAMP_OFFSET', '+00:00'),
            mode_config=load_json(os.getenv('MODE_CALIBRATION', 'config/student2/drift_calibration_pre_replay.json')),
            command_config=load_json(os.getenv('COMMAND_CALIBRATION', 'config/student2/loaded_command_calibration.json')),
        )

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            LOG.error('MQTT connection refused: %s', reason_code)
            return
        client.subscribe([(c.SNAPSHOT_TOPIC, 0), (c.CLOCK_TOPIC, 1), (c.ML_ANOMALY_TOPIC, 1)])
        LOG.info('Subscribed to %s, %s and %s', c.SNAPSHOT_TOPIC, c.CLOCK_TOPIC, c.ML_ANOMALY_TOPIC)

    def on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties):
        if reason_code:
            LOG.warning('MQTT disconnected: %s', reason_code)

    def on_message(self, client, userdata, message):
        try:
            payload = json.loads(message.payload.decode('utf-8'))
            if message.topic == c.CLOCK_TOPIC:
                status = str(payload.get('status', 'unknown'))
                # A fresh (not retained) warmup/running message after a finished run means a NEW
                # replay run. Start from a clean state; otherwise every snapshot of the new run
                # would be ignored as "old" whenever its row numbers are lower than the last run's.
                new_run = (not message.retain and status in (c.STATUS_WARMUP, c.STATUS_RUNNING)
                           and self.latest_status in ('awaiting_replay', c.STATUS_FINISHED, c.STATUS_STOPPED))
                if new_run:
                    self.processor = self.new_processor()
                    self.last_signature = None
                    LOG.info('New replay run started: twin state reset')
                self.latest_status = status
                if self.latest_status in (c.STATUS_FINISHED, c.STATUS_STOPPED) and self.processor.last_result:
                    self.publish(self.processor.last_result, force=True)
                return
            if message.topic == c.ML_ANOMALY_TOPIC:
                result = self.processor.process_ml(payload)
            elif message.topic == c.SNAPSHOT_TOPIC:
                result = self.processor.process(payload)
            else:
                return
            if result is None:
                return
            signature = (result['mode'], result['health'], tuple(result['warnings']),
                         tuple(result['diagnostics']), tuple(result['drift']['alerts']))
            now = time.monotonic()
            if (message.topic == c.ML_ANOMALY_TOPIC or now - self.last_published >= self.publish_interval
                    or signature != self.last_signature):
                self.publish(result)
                self.last_published = now
                self.last_signature = signature
            final_ml = message.topic == c.ML_ANOMALY_TOPIC and result['ml']['matches_snapshot']
            if self.write_preview and (now - self.last_preview >= self.preview_interval or final_ml):
                self.output.mkdir(parents=True, exist_ok=True)
                # HTML is an output artifact; browser needs refresh, not continuously connected.
                path = self.output / 'apu_schematic.html'
                html = render_apu_html(self.processor.engine.current_state(), result['ml'])
                html = html.replace('<head>', '<head><meta http-equiv="refresh" content="2">', 1)
                path.write_text(html, encoding='utf-8')
                if self.graph:
                    self.graph.update(self.processor.engine.current_state())
                    (self.output / 'apu_state.ttl').write_text(self.graph.serialize(), encoding='utf-8')
                self.last_preview = now
        except (ValueError, KeyError, TypeError) as error:
            LOG.warning('Rejected replay message on %s: %s', message.topic, error)
        except Exception:
            LOG.exception('Unhandled twin update error')

    def publish(self, result, force=False):
        document = dict(result, replay_status=self.latest_status)
        info = self.client.publish(c.TWIN_STATE_TOPIC, json.dumps(document, allow_nan=False), qos=1, retain=True)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            LOG.warning('Unable to queue twin state publish: %s', info.rc)

    def run(self):
        LOG.info('Starting representation engine on %s:%s', c.MQTT_HOST, c.MQTT_PORT)
        self.client.connect(c.MQTT_HOST, c.MQTT_PORT, keepalive=60)
        self.client.loop_forever(retry_first_connection=True)


if __name__ == '__main__':
    TwinSubscriber().run()
