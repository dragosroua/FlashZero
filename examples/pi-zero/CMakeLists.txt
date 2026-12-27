add_executable(llama-pi-zero pi-zero.cpp)
target_link_libraries(llama-pi-zero PRIVATE llama)
target_compile_features(llama-pi-zero PRIVATE cxx_std_17)
install(TARGETS llama-pi-zero RUNTIME)
