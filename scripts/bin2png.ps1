# Convert __repro_*.bin (int32 w, int32 h, then RGB bytes) to PNG for review.
Add-Type -AssemblyName System.Drawing
Get-ChildItem "__repro_*.bin" | ForEach-Object {
    $bytes = [System.IO.File]::ReadAllBytes($_.FullName)
    $w = [BitConverter]::ToInt32($bytes, 0)
    $h = [BitConverter]::ToInt32($bytes, 4)
    $bmp = New-Object System.Drawing.Bitmap($w, $h, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
    $rect = New-Object System.Drawing.Rectangle(0, 0, $w, $h)
    $data = $bmp.LockBits($rect, [System.Drawing.Imaging.ImageLockMode]::WriteOnly, $bmp.PixelFormat)
    $stride = $data.Stride
    $row = New-Object byte[] ($stride)
    for ($y = 0; $y -lt $h; $y++) {
        $src = 8 + $y * $w * 3
        for ($x = 0; $x -lt $w; $x++) {
            $row[$x * 3] = $bytes[$src + $x * 3 + 2]     # B
            $row[$x * 3 + 1] = $bytes[$src + $x * 3 + 1] # G
            $row[$x * 3 + 2] = $bytes[$src + $x * 3]     # R
        }
        [System.Runtime.InteropServices.Marshal]::Copy($row, 0, [IntPtr]($data.Scan0.ToInt64() + $y * $stride), $w * 3)
    }
    $bmp.UnlockBits($data)
    $out = $_.FullName -replace "\.bin$", ".png"
    $bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    Write-Host "wrote $out"
}
