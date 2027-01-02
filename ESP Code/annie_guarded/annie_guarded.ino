// Guarded ESP8266 motor controller. Upload this INSTEAD OF the legacy sketch.
// The original eye-display pins D1/D2 are reserved here for optional I2C range sensing.
#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <ArduinoJson.h>
#include <math.h>
#include "local_config.h"

#ifndef ANNIE_HAS_VL53L0X
#define ANNIE_HAS_VL53L0X 0
#endif
#if ANNIE_HAS_VL53L0X
#include <Wire.h>
#include <Adafruit_VL53L0X.h>
Adafruit_VL53L0X rangeSensor;
#endif

constexpr int ENA = 14, ENB = 12;
constexpr int R1 = 15, R2 = 13, L1 = 2, L2 = 0;
// External 10k pulldown; NC emergency switch connects GPIO16 to 3.3V.
// Opening the switch or breaking its wire must read LOW. Verify before powering motors.
constexpr int ESTOP_PIN = 16;
constexpr float CLEARANCE_M = 0.45f;
constexpr uint32_t RANGE_FRESH_MS = 350, WATCHDOG_MS = 400, MAX_PULSE_MS = 200;
ESP8266WebServer server(80);
bool armed = false, estop = false, moving = false, rangeValid = false, sensorReady = false;
float rangeM = 0;
uint32_t rangeAt = 0, moveUntil = 0, commandAt = 0, lastRangePoll = 0;
String recentIds[32];
uint8_t nextId = 0;

void stopMotors() {
  analogWrite(ENA, 0); analogWrite(ENB, 0);
  digitalWrite(R1, LOW); digitalWrite(R2, LOW);
  digitalWrite(L1, LOW); digitalWrite(L2, LOW);
  moving = false;
}

bool physicalStop() { return digitalRead(ESTOP_PIN) != HIGH; }
bool clearFront() {
  return rangeValid && (uint32_t)(millis() - rangeAt) <= RANGE_FRESH_MS && rangeM > CLEARANCE_M;
}

void guardTick() {
  if (physicalStop()) { estop = true; armed = false; stopMotors(); }
  // Losing clearance disarms the board; recovering the reading cannot resume motion.
  if (armed && !clearFront()) { armed = false; stopMotors(); }
  if (moving && (!armed || estop ||
      (int32_t)(millis() - moveUntil) >= 0 || (uint32_t)(millis() - commandAt) > WATCHDOG_MS)) {
    stopMotors();
  }
}

void pollRange() {
  if (millis() - lastRangePoll < 10) return;
  lastRangePoll = millis();
#if ANNIE_HAS_VL53L0X
  if (sensorReady) {
    // Poll readiness, never wait for a complete sensor measurement in the motor loop.
    if (rangeSensor.isRangeComplete()) {
      uint16_t millimeters = rangeSensor.readRangeResult();
      rangeValid = rangeSensor.Status == VL53L0X_ERROR_NONE &&
                   rangeSensor.readRangeStatus() == 0 && millimeters > 0 && millimeters != 0xffff;
      if (rangeValid) { rangeM = millimeters / 1000.0f; rangeAt = millis(); }
    }
  }
#else
  rangeValid = false; // Missing sensor never becomes simulated clearance on real firmware.
#endif
}

bool authorized() {
  if (strlen(ANNIE_ROBOT_KEY) < 16 || strncmp(ANNIE_ROBOT_KEY, "CHANGE-", 7) == 0 ||
      server.header("X-Annie-Key") != ANNIE_ROBOT_KEY) {
    server.send(401, "application/json", "{\"error\":\"unauthorized\"}"); return false;
  }
  return true;
}

void replyStatus() {
  JsonDocument result;
  result["protocol"] = "annie-guard-v1";
  result["armed"] = armed; result["estop"] = estop;
  result["range_valid"] = rangeValid && (millis() - rangeAt <= RANGE_FRESH_MS);
  result["range_age_ms"] = (uint32_t)(millis() - rangeAt);
  if (rangeValid) result["range_m"] = rangeM; else result["range_m"] = nullptr;
  // Single forward sensor: turning/reversing is never authorized by this firmware.
  result["coverage"] = "front"; result["moving"] = moving;
  String body; serializeJson(result, body); server.send(200, "application/json", body);
}

void setup() {
  for (int pin : {ENA, ENB, R1, R2, L1, L2}) pinMode(pin, OUTPUT);
  pinMode(ESTOP_PIN, INPUT);
  analogWriteRange(1023); analogWriteFreq(1000);
  stopMotors();
#if ANNIE_HAS_VL53L0X
  Wire.begin(4, 5); // SDA D2, SCL D1. Do not connect the original eyes to these pins.
  Wire.setClock(100000);
  Wire.setClockStretchLimit(2000);
  sensorReady = rangeSensor.begin();
  if (sensorReady) sensorReady = rangeSensor.startRangeContinuous(50);
#endif
  WiFi.softAP(ANNIE_WIFI_SSID, ANNIE_WIFI_PASSWORD);
  const char* headers[] = {"X-Annie-Key"};
  server.collectHeaders(headers, 1);
  server.on("/status", HTTP_GET, []() { if (authorized()) { guardTick(); replyStatus(); } });
  server.on("/stop", HTTP_POST, []() {
    if (!authorized()) return;
    stopMotors();
    JsonDocument doc;
    if (deserializeJson(doc, server.arg("plain")) || !doc["emergency"].is<bool>()) {
      estop = true; armed = false;
    } else if (doc["emergency"].as<bool>()) { estop = true; armed = false; }
    replyStatus();
  });
  server.on("/reset", HTTP_POST, []() {
    if (!authorized()) return;
    stopMotors(); armed = false;
    if (physicalStop()) { server.send(409, "application/json", "{\"error\":\"physical_stop_open\"}"); return; }
    estop = false; replyStatus();
  });
  server.on("/arm", HTTP_POST, []() {
    if (!authorized()) return;
    guardTick();
    if (estop || physicalStop() || !clearFront()) {
      server.send(409, "application/json", "{\"error\":\"clearance_or_stop_interlock\"}"); return;
    }
    stopMotors(); armed = true; replyStatus();
  });
  server.on("/motion", HTTP_POST, []() {
    if (!authorized()) return;
    JsonDocument doc;
    if (server.arg("plain").length() > 256 || deserializeJson(doc, server.arg("plain")) ||
        !doc["linear"].is<float>() || !doc["angular"].is<float>() ||
        !doc["duration"].is<float>() || !doc["id"].is<const char*>()) {
      stopMotors(); server.send(400, "application/json", "{\"error\":\"bad_command\"}"); return;
    }
    float linear = doc["linear"], angular = doc["angular"], duration = doc["duration"];
    String id = doc["id"].as<String>();
    if (!isfinite(linear) || !isfinite(angular) || !isfinite(duration) ||
        linear < 0 || linear > .2f || angular != 0 || duration <= 0 || duration * 1000 > MAX_PULSE_MS ||
        id.length() < 8 || id.length() > 64) {
      stopMotors(); server.send(400, "application/json", "{\"error\":\"outside_motion_limits\"}"); return;
    }
    guardTick();
    if (!armed || estop || !clearFront()) {
      stopMotors(); server.send(409, "application/json", "{\"error\":\"interlock\"}"); return;
    }
    for (const String& previous : recentIds) {
      if (previous == id) { replyStatus(); return; } // Do not renew an old pulse on retry.
    }
    recentIds[nextId] = id; nextId = (nextId + 1) % 32;
    if (linear == 0) { stopMotors(); replyStatus(); return; }
    // Normalized drive commands, NOT calibrated m/s. Verify motor polarity on a stand.
    digitalWrite(R1, HIGH); digitalWrite(R2, LOW);
    digitalWrite(L1, HIGH); digitalWrite(L2, LOW);
    int pwm = (int)(linear * 1023);
    analogWrite(ENA, pwm); analogWrite(ENB, pwm);
    commandAt = millis(); moveUntil = commandAt + (uint32_t)(duration * 1000);
    moving = true; replyStatus();
  });
  server.onNotFound([]() { server.send(404, "application/json", "{\"error\":\"unsupported_endpoint\"}"); });
  server.begin();
}

void loop() {
  guardTick();
  pollRange();
  guardTick();
  server.handleClient();
  guardTick();
  yield();
}
