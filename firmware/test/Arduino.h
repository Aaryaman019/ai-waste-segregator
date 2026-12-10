#pragma once
#include <cstdio>
#include <cstdint>
#include <cctype>
#include <algorithm>
#include <string>
#include <deque>
using std::min; using std::max;
#define HIGH 1
#define LOW 0
#define INPUT_PULLUP 2
#define OUTPUT 1
extern unsigned long g_ms; extern int g_pin[64]; extern std::deque<char> g_rx; extern std::string g_log;
inline unsigned long millis(){return g_ms;}
inline int digitalRead(int p){return g_pin[p];}
inline void digitalWrite(int p,int v){g_pin[p]=v;}
inline void pinMode(int,int){}
inline bool ledcAttach(int,int,int){return true;}
inline void ledcWrite(int,int){}
struct SerialC{ void begin(int){} int available(){return (int)g_rx.size();} int read(){char c=g_rx.front();g_rx.pop_front();return c;}
 template<class...A> void printf(const char*f,A...a){char b[256];snprintf(b,256,f,a...);g_log+=b;}
 void println(const char*s){g_log+=s;g_log+="\n";} };
extern SerialC Serial;
