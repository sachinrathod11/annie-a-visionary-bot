#pragma once
// Copy to local_config.h. That file is ignored by Git.
#define ANNIE_WIFI_SSID "Annie-Guarded"
#define ANNIE_WIFI_PASSWORD "CHANGE-THIS-PASSWORD"
#define ANNIE_ROBOT_KEY "CHANGE-THIS-TO-A-UNIQUE-LONG-KEY"
// Set to 1 only after installing and wiring the VL53L0X sensor.
#ifndef ANNIE_HAS_VL53L0X
#define ANNIE_HAS_VL53L0X 0
#endif
