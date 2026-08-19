A collection of tools to help analyze the videos from `2024AgileCupMetadata_ScribeNotes_CameraInfo.xlsx`

Summary of tools:
- `copy_files.py`:                 script to copy video files from the directory containing all the videos
                                   to a local directory using a local sheet which has less rows (to save hard drive space)
- `create_obstacle_boundaries.py`: script to load videos from each camera for a particular run and let user draw
                                   boundary boxes around each obstacle to prepare for automatic detection
- `detect_camera_movement.py`:     script to evaluate how much each camera moves through each run of a particular course
- `filter_templates.py`:           generates the template filter to detect tap tap tap audio for each camera using data in excel sheet
- `find_obstacle_timings.py`:      uses the obstacle boundaries to estimate when obstacles are being taken
- `refine_timings_dir_setup.py`:   script to prepare file system for use with `MMData` tool (the tool modification isn't finished
                                   so this tool isn't useful).
- `sync_grid_robust.py`:           creates a mosaic video of each cam for each run after syncing all the videos.
- `validate.py`:                   runs the file validation on each video file and reports any errors
