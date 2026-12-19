# Wearable Fall Detection with Accelerometers

A wearable fall detector watches body movement and raises an alert when a person
falls and cannot get up. The classic hardware starting point is a three-axis
accelerometer such as the ADXL345, which measures acceleration along the x, y,
and z axes many times per second. An Arduino sketch can read those axes over an
I2C bus, but a single threshold rule, for example alerting whenever one axis
spikes past a fixed value, is fragile. Sitting down quickly, dropping the
device, or bumping into a door can all produce a large spike without a fall,
while a slow slide from a chair may produce only a modest spike.

A machine learning approach treats fall detection as a classification problem
over short windows of accelerometer signal. Useful features engineered from
each window include the signal magnitude vector, which combines the three axes
into one overall intensity; jerk, the rate of change of acceleration; variance
within the window, which captures how unsettled the movement is; and signal
magnitude area, the accumulated absolute acceleration over the window. A real
fall usually shows a brief free-fall dip, a sharp impact peak, and then a
period of stillness, and these features together describe that pattern far
better than any single axis threshold.

Evaluation needs care because falls are rare compared with everyday activity.
Accuracy alone is misleading: a detector that never alerts can look accurate
while missing every fall. Recall matters most, because a missed fall can leave
an injured person without help, but precision also matters because constant
false alarms make people stop wearing the device. Reporting precision, recall,
F1 score, and a confusion matrix gives an honest picture. Data should also be
split by person rather than by random window, so the model is tested on people
it has never seen instead of memorising one person's movement style.

Privacy is a design advantage of accelerometers over cameras. An accelerometer
records motion, not images, so it can monitor a bedroom or bathroom without
filming anyone. Processing can also happen on the device itself, sending only
an alert event rather than a continuous stream of raw movement data. A sensible
product path is therefore: sense with the accelerometer, classify windows on
the device or a nearby phone, confirm stillness after impact, and only then
notify a carer with the time and location of the suspected fall.
