#pragma once
#define ANNIE_WIFI_SSID "Annie-Bench"
#define ANNIE_WIFI_PASSWORD "CHANGE-THIS-PASSWORD"
#define ANNIE_ROBOT_KEY "CHANGE-THIS-TO-A-UNIQUE-LONG-KEY"
// This sketch has NO range interlock. Disabled by default; bench/stand testing only.
#ifndef ANNIE_LEGACY_ENABLE_MOTION
#define ANNIE_LEGACY_ENABLE_MOTION 0
#endif
