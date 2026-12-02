"""Round-trip check: subscribe to a test topic, publish to it, wait for it back.

Usage: uv run python src/check_broker.py
"""
import sys
import time
import uuid

import paho.mqtt.client as mqtt

from contract import MQTT_HOST, MQTT_PORT

TOPIC = f"metropt/test/{uuid.uuid4().hex[:8]}"
received = []


def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe(TOPIC, qos=1)


def on_subscribe(client, userdata, mid, reason_codes, properties):
    client.publish(TOPIC, "ping", qos=1)


def on_message(client, userdata, message):
    received.append(message.payload.decode())


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_subscribe = on_subscribe
client.on_message = on_message

try:
    client.connect(MQTT_HOST, MQTT_PORT)
except OSError as error:
    sys.exit(f"FAILED: cannot reach broker at {MQTT_HOST}:{MQTT_PORT} ({error}). "
             "Is it running? Try: docker compose up -d mosquitto")

client.loop_start()
deadline = time.time() + 5
while not received and time.time() < deadline:
    time.sleep(0.05)
client.loop_stop()
client.disconnect()

if received:
    print(f"Broker OK: message sent and received back via {MQTT_HOST}:{MQTT_PORT}")
else:
    sys.exit(f"FAILED: connected to {MQTT_HOST}:{MQTT_PORT} but the test message never came back")
