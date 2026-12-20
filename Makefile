CC := clang
CFLAGS := -O2 -Wall -Wextra -fobjc-arc -fPIC -Wno-unused-function

INTERPOSE_TARGET := native/libmsight.dylib
TELEMETRY_TARGET := native/libmsight_telemetry.dylib
DEMO_TARGET := native/msight_demo

.PHONY: all clean

all: $(INTERPOSE_TARGET) $(TELEMETRY_TARGET) $(DEMO_TARGET)

$(INTERPOSE_TARGET): native/msight_interpose.m native/msight_api.h
	$(CC) $(CFLAGS) -shared -framework Foundation -framework Metal native/msight_interpose.m -o $(INTERPOSE_TARGET)

$(TELEMETRY_TARGET): native/msight_telemetry.m
	$(CC) $(CFLAGS) -shared -framework Foundation -framework CoreFoundation -framework IOKit native/msight_telemetry.m -o $(TELEMETRY_TARGET)

$(DEMO_TARGET): native/msight_demo.m
	$(CC) $(CFLAGS) -framework Foundation -framework Metal native/msight_demo.m -o $(DEMO_TARGET)

clean:
	rm -f $(INTERPOSE_TARGET) $(TELEMETRY_TARGET) $(DEMO_TARGET)
