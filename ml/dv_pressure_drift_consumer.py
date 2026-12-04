"""Independent MQTT DV_pressure data-drift service; no ML-model changes.

Subscribes to Student 1 complete snapshots. Publishes retained alerts on
metropt/ml/data_drift/dv_pressure; does not modify Student 2 twin/state.
"""
from __future__ import annotations
import json
import logging
import os
from datetime import datetime
from pathlib import Path
import paho.mqtt.client as mqtt

try:
    from .dv_pressure_drift import DVPressureDriftMonitor
except ImportError:
    from dv_pressure_drift import DVPressureDriftMonitor

logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
LOG=logging.getLogger('dv-pressure-drift')
SNAPSHOT_TOPIC='metropt/apu/snapshot'
OUTPUT_TOPIC='metropt/ml/data_drift/dv_pressure'

class DriftConsumer:
    def __init__(self):
        config_path=Path(os.environ.get('DV_DRIFT_CONFIG','config/data_drift/dv_pressure_baseline.json'))
        self.monitor=DVPressureDriftMonitor(json.loads(config_path.read_text(encoding='utf-8')))
        self.count=0
        self.client=mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,client_id='metropt-dv-pressure-drift')
        self.client.on_connect=self.on_connect
        self.client.on_message=self.on_message

    def on_connect(self,client,userdata,flags,reason_code,properties):
        if reason_code.is_failure:
            LOG.error('MQTT connection refused: %s',reason_code)
        else:
            client.subscribe(SNAPSHOT_TOPIC,qos=0)
            LOG.info('Subscribed to %s',SNAPSHOT_TOPIC)

    def on_message(self,client,userdata,message):
        if message.topic!=SNAPSHOT_TOPIC:
            return
        try:
            data=json.loads(message.payload.decode('utf-8'))
            values=data['values']
            ts=datetime.fromisoformat(data['ts'])
            result=self.monitor.update(ts,int(data['seq']),float(values['DV_pressure']),int(values['DV_eletric']))
            self.count+=1
            # Only publish completed checks and reset events; don't flood MQTT with warmup rows.
            if result['status']=='evaluated' or result['reset_after_gap']:
                info=client.publish(OUTPUT_TOPIC,json.dumps(result,allow_nan=False),qos=1,retain=True)
                if info.rc!=mqtt.MQTT_ERR_SUCCESS:
                    LOG.warning('Publish not queued: %s',info.rc)
                if result['status']=='evaluated':
                    LOG.info('DV_pressure residual mean=%.4f bar threshold=%.4f drift=%s checks=%s',
                             result['rolling_adjusted_mean_bar'],result['threshold_abs_adjusted_mean_bar'],result['drift_detected'],result['triggered_checks'])
        except (KeyError,ValueError,TypeError) as error:
            LOG.warning('Rejected invalid snapshot: %s',error)
        except Exception:
            LOG.exception('Unexpected data-drift error')

    def run(self):
        self.client.connect(os.getenv('MQTT_HOST','mosquitto'),int(os.getenv('MQTT_PORT','1883')),keepalive=60)
        self.client.loop_forever(retry_first_connection=True)

if __name__=='__main__':
    DriftConsumer().run()
