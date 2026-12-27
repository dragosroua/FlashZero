# Use a compiler and Linux sysroot built for ARMv6 hard-float.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR arm)

if(NOT DEFINED ENV{CC} OR NOT DEFINED ENV{CXX})
    message(FATAL_ERROR "Set CC and CXX to the ARMv6 Linux hard-float cross-compilers")
endif()
set(CMAKE_C_COMPILER "$ENV{CC}")
set(CMAKE_CXX_COMPILER "$ENV{CXX}")

set(_pi_zero_flags "-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard -marm -D_FILE_OFFSET_BITS=64")
set(CMAKE_C_FLAGS_INIT "${_pi_zero_flags}")
set(CMAKE_CXX_FLAGS_INIT "${_pi_zero_flags}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-static-libstdc++ -static-libgcc")

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
