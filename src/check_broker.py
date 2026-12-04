"""Quick test: can I reach the MQTT broker, and does a message come back?

It subscribes to a random test topic, publishes "ping" to that same topic,
and waits (max 5 s) to receive it. If it comes back, sending AND receiving
through the broker both work, which is exactly what the replay and twin need.

Run it:  uv run python src/check_broker.py
"""
import sys
import time
import uuid

import paho.mqtt.client as mqtt

from contract import MQTT_HOST, MQTT_PORT

# A random topic name, so we never pick up someone else's test message.
TOPIC = f"metropt/test/{uuid.uuid4().hex[:8]}"
received = []


# These three functions are "callbacks": paho calls them when something happens.
def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe(TOPIC, qos=1)  # step 1: once connected, start listening


def on_subscribe(client, userdata, mid, reason_codes, properties):
    client.publish(TOPIC, "ping", qos=1)  # step 2: once listening, send the ping


def on_message(client, userdata, message):
    received.append(message.payload.decode())  # step 3: the ping came back


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_subscribe = on_subscribe
client.on_message = on_message

try:
    client.connect(MQTT_HOST, MQTT_PORT)
except OSError as error:
    sys.exit(f"FAILED: cannot reach broker at {MQTT_HOST}:{MQTT_PORT} ({error}). "
             "Is it running? Try: docker compose up -d mosquitto")

client.loop_start()  # paho handles the network in the background from here
deadline = time.time() + 5
while not received and time.time() < deadline:
    time.sleep(0.05)
client.loop_stop()
client.disconnect()

if received:
    print(f"Broker OK: message sent and received back via {MQTT_HOST}:{MQTT_PORT}")
else:
    sys.exit(f"FAILED: connected to {MQTT_HOST}:{MQTT_PORT} but the test message never came back")
