// Legacy eyes/motor BENCH sketch. Use annie_guarded for sensor-gated operation.
#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <ArduinoJson.h>
#include <MD_MAX72xx.h>
#include <SPI.h>
#include <math.h>
#include "MD_RobotEyes.h"
#include "local_config.h"

constexpr int ENA=14, ENB=12, R1=15, R2=13, L1=2, L2=0;
ESP8266WebServer server(80);
MD_MAX72XX matrices(MD_MAX72XX::FC16_HW, 4, 5, 16, 2);
MD_RobotEyes eyes;
bool moving=false;
uint32_t deadline=0, blinkAt=0;
bool blink=false;

void stopMotors() {
  analogWrite(ENA,0); analogWrite(ENB,0);
  digitalWrite(R1,LOW); digitalWrite(R2,LOW);
  digitalWrite(L1,LOW); digitalWrite(L2,LOW);
  moving=false;
}

bool authorized() {
  if (strlen(ANNIE_ROBOT_KEY)<16 || strncmp(ANNIE_ROBOT_KEY,"CHANGE-",7)==0 ||
      server.header("X-Annie-Key")!=ANNIE_ROBOT_KEY) {
    server.send(401,"application/json","{\"error\":\"unauthorized\"}"); return false;
  }
  return true;
}

void setMotor(int enable,int first,int second,float value) {
  digitalWrite(first,value>0 ? HIGH:LOW);
  digitalWrite(second,value<0 ? HIGH:LOW);
  // Proportional PWM, with no unconditional 78% minimum.
  analogWrite(enable,(int)(constrain(fabsf(value),0.f,1.f)*1023));
}

void setup() {
  for (int pin:{ENA,ENB,R1,R2,L1,L2}) pinMode(pin,OUTPUT);
  analogWriteRange(1023); analogWriteFreq(1000); stopMotors();
  WiFi.softAP(ANNIE_WIFI_SSID,ANNIE_WIFI_PASSWORD);
  server.collectHeaders("X-Annie-Key");
  server.on("/",HTTP_GET,[](){
    server.send(200,"text/html",R"HTML(
      <!doctype html><title>Annie legacy bench control</title>
      <h2>Legacy bench control: no obstacle sensor</h2>
      <input id="key" type="password" placeholder="Robot key">
      <button onclick="move(.15,0)">Forward</button>
      <button onclick="move(-.15,0)">Backward</button>
      <button onclick="move(0,.2)">Left</button>
      <button onclick="move(0,-.2)">Right</button>
      <button onclick="fetch('/stop',{method:'POST',headers:headers()})">Stop</button>
      <script>
      function headers(){return {'X-Annie-Key':document.getElementById('key').value,'Content-Type':'application/json'}}
      function move(l,a){fetch('/twist',{method:'POST',headers:headers(),body:JSON.stringify([l,a,.2])})}
      </script>)HTML");
  });
  server.on("/stop",HTTP_POST,[](){
    if (!authorized()) return;
    stopMotors(); server.send(200,"application/json","{\"stopped\":true}");
  });
  server.on("/twist",HTTP_POST,[](){
    if (!authorized()) return;
#if !ANNIE_LEGACY_ENABLE_MOTION
    server.send(403,"application/json","{\"error\":\"bench_motion_disabled\"}"); return;
#else
    JsonDocument doc;
    if (server.arg("plain").length()>128 || deserializeJson(doc,server.arg("plain")) ||
        !doc.is<JsonArray>() || doc.size()!=3 || !doc[0].is<float>() ||
        !doc[1].is<float>() || !doc[2].is<float>()) {
      stopMotors(); server.send(400,"application/json","{\"error\":\"bad_command\"}"); return;
    }
    float linear=doc[0], angular=doc[1], seconds=doc[2];
    if (!isfinite(linear)||!isfinite(angular)||!isfinite(seconds)||fabsf(linear)>1||
        fabsf(angular)>1||seconds<=0||seconds>2) {
      stopMotors(); server.send(400,"application/json","{\"error\":\"outside_limits\"}"); return;
    }
    // Positive angular is LEFT for both browser and Python command rules.
    float left=constrain(linear-angular,-1.f,1.f), right=constrain(linear+angular,-1.f,1.f);
    setMotor(ENA,R1,R2,right); // ENA is RIGHT
    setMotor(ENB,L1,L2,left);  // ENB is LEFT
    deadline=millis()+(uint32_t)(seconds*1000); moving=true;
    // Acknowledge acceptance immediately; never hold HTTP open until the move ends.
    server.send(200,"application/json","{\"accepted\":true}");
#endif
  });
  server.begin(); matrices.begin(); eyes.begin(&matrices);
  eyes.setAnimation(MD_RobotEyes::E_NEUTRAL,true);
}

void loop() {
  if (moving&&(int32_t)(millis()-deadline)>=0) stopMotors();
  server.handleClient(); eyes.runAnimation();
  if (millis()-blinkAt>2000) {
    blink=!blink; blinkAt=millis();
    eyes.setAnimation(blink?MD_RobotEyes::E_BLINK:MD_RobotEyes::E_NEUTRAL,true);
  }
  yield();
}
