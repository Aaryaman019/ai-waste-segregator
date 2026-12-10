#pragma once
extern int g_servo_angle[64];
struct ESP32PWM{ static void allocateTimer(int){} };
struct Servo{ int pin=-1; void setPeriodHertz(int){} void attach(int p,int,int){pin=p;} void write(int a){ if(pin>=0) g_servo_angle[pin]=a; } };
