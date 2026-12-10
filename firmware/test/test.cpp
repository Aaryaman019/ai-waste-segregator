#include "Arduino.h"
#include "ESP32Servo.h"
unsigned long g_ms=0; int g_pin[64]; std::deque<char> g_rx; std::string g_log; SerialC Serial; int g_servo_angle[64];
#include "../waste_segregator_esp32/waste_segregator_esp32.ino"
#include <vector>
int pushes1=0,pushes2=0; int prev1=0,prev2=0;
void step(int ms){ for(int i=0;i<ms;i++){ g_ms++; loop(); int a1=g_servo_angle[PIN_SERVO1],a2=g_servo_angle[PIN_SERVO2];
  if(a1==SERVO_PUSH&&prev1!=SERVO_PUSH)pushes1++; if(a2==SERVO_PUSH&&prev2!=SERVO_PUSH)pushes2++; prev1=a1;prev2=a2;} }
// object passes a sensor: active LOW for 'dur' ms
struct Ev{int t; int pin; int dur;};
int main(){
  for(int i=0;i<64;i++) g_pin[i]=HIGH;
  setup();
  // items: P, N, R, P(late result), N(result before IR1)
  // belt: IR1 at t, IR2 at t+1500, IR3 at t+2500 ; each object blocks sensor 300 ms
  std::vector<std::pair<int,char>> items={{1000,'P'},{3000,'N'},{5000,'R'},{7000,'P'},{9000,'N'}};
  std::vector<std::pair<int,std::pair<int,int>>> ev; // time, (pin, level)
  std::vector<std::pair<int,char>> rx;
  for(size_t k=0;k<items.size();k++){ int t=items[k].first;
    for(auto [off,pin] : std::vector<std::pair<int,int>>{{0,PIN_IR1},{1500,PIN_IR2},{2500,PIN_IR3}}){ ev.push_back({t+off,{pin,LOW}}); ev.push_back({t+off+300,{pin,HIGH}}); }
    int rt = (k==3)? t+1600 : (k==4)? t-200 : t+700;   // k=3 result too late (after IR2), k=4 result before IR1
    rx.push_back({rt,items[k].second}); }
  for(int t=0;t<14000;t++){ for(auto&e:ev) if(e.first==t) g_pin[e.second.first]=e.second.second; for(auto&r:rx) if(r.first==t) g_rx.push_back(r.second); step(1);} 
  printf("%s\n",g_log.c_str());
  printf("servo1 pushes=%d (expect 1: item1 P; item4 P result came after IR2 -> not pushed by servo1)\nservo2 pushes=%d (expect 2: items 2 and 5)\n",pushes1,pushes2);
}
