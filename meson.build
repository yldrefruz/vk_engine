project(
  'vk-engine',
  'cpp',
  version: '0.1',
  meson_version: '>= 1.3.0',
  default_options: ['warning_level=3', 'cpp_std=c++20'],
)

dxmath_dep = dependency('directxmath', fallback: ['directxmath', 'directxmath_dep'])
sdl3_dep = dependency('sdl3', fallback: ['sdl3'])
vulkan_headers_dep = dependency('vulkan-headers', fallback: ['vulkan-headers', 'vulkan_headers_dep'])
spdlog_dep = dependency('spdlog', fallback: ['spdlog'])
entt_dep = dependency('entt', fallback: ['entt'])
vulkan_memory_allocator_dep = dependency('vulkan-memory-allocator', fallback: ['vulkan-memory-allocator', 'vma_allocator_dep'])
fastgltf_dep = dependency('fastgltf', fallback: ['fastgltf'])
vulkan_dep = dependency('vulkan')

dependencies = [
  dxmath_dep,
  sdl3_dep,
  vulkan_headers_dep,
  spdlog_dep,
  entt_dep,
  fastgltf_dep,

  vulkan_memory_allocator_dep,
  vulkan_dep,
]

if host_machine.system() != 'windows'
  sal_dep = subproject('sal').get_variable('sal_dep')
  dependencies += sal_dep
endif

sources = ['src/vk_engine.cpp', 'src/window.cpp', 'src/vma_setup.cpp']

exe = executable(
  'vk-engine',
  sources,
  install: true,
  dependencies: dependencies,
  include_directories: ['src'],
)

test('basic', exe)
