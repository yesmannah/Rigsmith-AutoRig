import bpy, sys
zp = sys.argv[sys.argv.index('--')+1]
print("USER RES:", bpy.utils.resource_path('USER'))
bpy.ops.extensions.package_install_files(filepath=zp, repo='user_default', enable_on_install=True)
bpy.ops.wm.save_userpref()
import addon_utils
print([m.__name__ for m in addon_utils.modules() if 'mpfb' in m.__name__])
