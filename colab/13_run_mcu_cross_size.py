# 1. Install ARM Cortex-M7 and RISC-V 64-bit bare-metal cross-compilers
!apt-get update -qq && apt-get install -y -qq gcc-arm-none-eabi gcc-riscv64-unknown-elf

# 2. Cross-compile for ARM Cortex-M7 (Hard-Float FPU)
!arm-none-eabi-gcc -O3 -Wall -Werror -I. -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard -c mcu_firmware_port.c -o mcu_cortex_m7.o

# 3. Cross-compile for RISC-V RV64GC (64-bit Double-Precision FPU)
!riscv64-unknown-elf-gcc -O3 -Wall -Werror -I. -march=rv64gc -mabi=lp64d -c mcu_firmware_port.c -o mcu_riscv64.o

# 4. Compare Flash (.text) and static SRAM (.data + .bss) footprints
!arm-none-eabi-size mcu_cortex_m7.o && riscv64-unknown-elf-size mcu_riscv64.o
