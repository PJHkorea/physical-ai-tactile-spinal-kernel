!python3 generate_topo_rom.py --demo --out tactile_topo_rom.h
!gcc -O3 -Wall -DHOST_SIL_TEST mcu_firmware_port.c -lm -o mcu_sil_test && ./mcu_sil_test
!apt-get update -qq && apt-get install -y -qq gcc-arm-none-eabi && arm-none-eabi-gcc -O3 -Wall -Werror -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard -c mcu_firmware_port.c -o mcu_cortex_m7.o && arm-none-eabi-size mcu_cortex_m7.o
