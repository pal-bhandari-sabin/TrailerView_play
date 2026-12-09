cmake_minimum_required(VERSION 3.16)
project(TrailerViewBev LANGUAGES CXX)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
find_package(json-c CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_executable(trailerview_bev main.cpp bev.cpp)
target_compile_features(trailerview_bev PRIVATE cxx_std_17)
target_link_libraries(trailerview_bev PRIVATE ${OpenCV_LIBS} json-c::json-c Threads::Threads)
